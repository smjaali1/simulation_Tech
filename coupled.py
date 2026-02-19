"""
Solves the Stokes problem
    - ν Δu + ∇p = 0
    - div u     = 0
in the 2-D DFG benchmark configuration with boundary conditions
    u = u_D on the inlet
    u = 0 on the walls
    ν ∂u/∂n - pn = 0 on the outlet
using finite elements.
"""
import numpy as np
from ufl import div, dx, grad, inner, TrialFunction, TestFunction, dot
from mpi4py import MPI
from dolfinx import fem, io
from dolfinx.fem.petsc import LinearProblem
from ufl import (
    div,
    dx,
    grad,
    inner,
    TrialFunction,
    TestFunction,
)
from pathlib import Path

# Mesh
mesh_data = io.gmsh.read_from_msh("dfg_benchmark_2d.msh", MPI.COMM_WORLD, gdim=2)
domain = mesh_data.mesh
facet_tags = mesh_data.facet_tags

# Function spaces
degree = 1
V = fem.functionspace(
    domain, ("Lagrange", degree + 1, (2,))
)  # the velocity space is vector-valued
Q = fem.functionspace(domain, ("Lagrange", degree))

# Tracer function space (scalar, same degree as velocity)
Vc = fem.functionspace(domain, ("Lagrange", degree + 1))

# Variational formulation
u = TrialFunction(V)
p = TrialFunction(Q)
v = TestFunction(V)
q = TestFunction(Q)

nu = fem.Constant(domain, 1e-3)
f = fem.Constant(domain, (0.0, 0.0))

a = [
    [nu * inner(grad(u), grad(v)) * dx, -p * div(v) * dx],
    [-q * div(u) * dx, None],
]  # the zero block can be specified as None instead of 0 * p * q * dx
L = [inner(f, v) * dx, fem.Constant(domain, 0.0) * q * dx]


# Boundary conditions
def inflow_velocity(x):
    U = 0.3
    return (4.0 * U * x[1] * (0.41 - x[1]) / 0.41**2, 0.0 * x[1])
def inflow_concentration(x):
    """Tracer concentration at inlet: 1 for |y-0.2| <= 0.05, else 0."""
    values = np.zeros(x.shape[1])
    y = x[1]
    mask = np.abs(y - 0.2) <= 0.05
    values[mask] = 1.0
    return values

u_in = fem.Function(V)
u_in.interpolate(inflow_velocity)
inlet_dofs = fem.locate_dofs_topological(
    V, 1, facet_tags.find(1)
)  # The inlet is marked with facet tag 1 in the GEO file
bc_in = fem.dirichletbc(u_in, inlet_dofs)

u_wall = fem.Constant(domain, (0.0, 0.0))
wall_dofs = fem.locate_dofs_topological(
    V, 1, facet_tags.find(2)
)  # The top and bottom walls are marked with facet tag 2 in the GEO file
bc_wall = fem.dirichletbc(u_wall, wall_dofs, V)

obstacle_dofs = fem.locate_dofs_topological(
    V, 1, facet_tags.find(3)
)  # The obstacle is marked with facet tag 3 in the GEO file
bc_obstacle = fem.dirichletbc(u_wall, obstacle_dofs, V)

bcs = [bc_in, bc_wall, bc_obstacle]

# Linear system of equations
problem = LinearProblem(
    a,
    L,
    bcs=bcs,
    kind="nest",  # the problem is specified blockwise = "nest" for PETSc
    petsc_options={"ksp_type": "none", "pc_type": "lu"},
    petsc_options_prefix="stokes_",
)

# # Block-diagonal bilinear form for preconditioning an iterative solver: Lapacian (uu-block) and mass matrix (pp-block)
# a_p = [[a[0][0], None], [None, p * q * dx]]
# problem = LinearProblem(
#     a,
#     L,
#     bcs=bcs,
#     kind="nest",
#     P=a_p,  # block-diagonal preconditioner
#     petsc_options={
#         "ksp_type": "gmres",
#         "ksp_monitor": None,
#         "pc_type": "fieldsplit",
#         "pc_fieldsplit_type": "additive",  # fieldsplit of type additive means: block-diagonal preconditioning
#         "fieldsplit_0_ksp_type": "preonly",  # block 0 = the uu-block uses 1 AMG iteration as preconditioner
#         "fieldsplit_0_pc_type": "hypre",
#         "fieldsplit_0_pc_hypre_type": "boomeramg",
#         "fieldsplit_1_ksp_type": "none",  # block 1 = the pp-block uses 1 Jacobi iteration as preconditioner
#         "fieldsplit_1_pc_type": "jacobi",
#     },
#     petsc_options_prefix="stokes_",
# )

uh, ph = problem.solve()
uh.name = "Velocity"
ph.name = "Pressure"
# ---------- Tracer equation ----------
# Test and trial functions for tracer
c = TrialFunction(Vc)
d = TestFunction(Vc)

# Diffusivity constant
D_const = fem.Constant(domain, 5e-4)

# Weak form: ∫ (D ∇c·∇d + (u·∇c) d) dx = 0
a_c = D_const * inner(grad(c), grad(d)) * dx + d * dot(uh, grad(c)) * dx
L_c = fem.Constant(domain, 0.0) * d * dx

# Boundary condition: inflow concentration
inlet_facets = facet_tags.find(1)          # same tag as velocity inlet
c_in = fem.Function(Vc)
c_in.interpolate(inflow_concentration)
bc_c_inlet = fem.dirichletbc(c_in, fem.locate_dofs_topological(Vc, 1, inlet_facets))

bcs_c = [bc_c_inlet]

# Solve tracer problem
problem_c = LinearProblem(
    a_c, L_c, bcs=bcs_c,
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
  petsc_options_prefix="tracer_"
)
ch = problem_c.solve()
ch.name = "Tracer"

# Export numerical results
# Export numerical results
results_folder = Path("results")
results_folder.mkdir(exist_ok=True, parents=True)

# Velocity 
with io.VTXWriter(domain.comm, results_folder / "velocity.bp", [uh]) as vtx:
    vtx.write(0.0)

# Pressure 
with io.VTXWriter(domain.comm, results_folder / "pressure.bp", [ph]) as vtx:
 
   vtx.write(0.0)

# Tracer
with io.VTXWriter(domain.comm, results_folder / "tracer.bp", [ch]) as vtx:
    vtx.write(0.0)
