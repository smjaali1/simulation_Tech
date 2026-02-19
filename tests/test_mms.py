import numpy as np
from mpi4py import MPI
from dolfinx import fem, mesh, io
from dolfinx.fem.petsc import LinearProblem
from ufl import (div, dx, grad, inner, TrialFunction, TestFunction,
                 Constant, dot, SpatialCoordinate, sin, cos, pi, as_vector)
import sys

# Create unit square mesh
nx = 20
domain = mesh.create_unit_square(MPI.COMM_WORLD, nx, nx, mesh.CellType.triangle)

# Function spaces
degree = 1
V = fem.functionspace(domain, ("Lagrange", degree+1, (2,)))
Q = fem.functionspace(domain, ("Lagrange", degree))
Vc = fem.functionspace(domain, ("Lagrange", degree+1))

# Manufactured solutions
x = SpatialCoordinate(domain)
u_exact = as_vector([sin(pi*x[0])*cos(pi*x[1]), -cos(pi*x[0])*sin(pi*x[1])])
p_exact = sin(pi*x[0])*cos(pi*x[1])
c_exact = cos(pi*x[0])*sin(pi*x[1])

# Parameters (same as benchmark)
nu = Constant(domain, 1e-3)
D_val = Constant(domain, 5e-4)

# Source term for Stokes (computed analytically)
f = as_vector([
    2*nu*pi**2 * sin(pi*x[0])*cos(pi*x[1]) + pi*cos(pi*x[0])*cos(pi*x[1]),
    2*nu*pi**2 * cos(pi*x[0])*sin(pi*x[1]) - pi*sin(pi*x[0])*sin(pi*x[1])
])

# Source term for tracer (computed analytically)
s = -pi*sin(pi*x[1])*cos(pi*x[1]) + 2*D_val*pi**2 * cos(pi*x[0])*sin(pi*x[1])

# --- Stokes problem ---
u, p = TrialFunction(V), TrialFunction(Q)
v, q = TestFunction(V), TestFunction(Q)
a = [[nu*inner(grad(u), grad(v))*dx, -p*div(v)*dx],
     [-q*div(u)*dx, None]]
L = [inner(f, v)*dx, Constant(domain, 0.0)*q*dx]

# Dirichlet BCs on entire boundary
tdim = domain.topology.dim
fdim = tdim - 1
domain.topology.create_connectivity(fdim, tdim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)

# Interpolate exact velocity for BC
u_bc = fem.Function(V)
u_bc.interpolate(lambda x: (np.sin(np.pi*x[0])*np.cos(np.pi*x[1]),
                            -np.cos(np.pi*x[0])*np.sin(np.pi*x[1])))
bc_u = fem.dirichletbc(u_bc, fem.locate_dofs_topological(V, fdim, boundary_facets))
bcs = [bc_u]

# Solve Stokes
problem = LinearProblem(a, L, bcs=bcs, kind="nest",
                        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                        petsc_options_prefix="stokes_mms_")
uh, ph = problem.solve()

# --- Tracer problem ---
c = TrialFunction(Vc)
d = TestFunction(Vc)
a_c = D_val * inner(grad(c), grad(d)) * dx + d * dot(uh, grad(c)) * dx
L_c = s * d * dx

c_bc = fem.Function(Vc)
c_bc.interpolate(lambda x: np.cos(np.pi*x[0])*np.sin(np.pi*x[1]))
bc_c = fem.dirichletbc(c_bc, fem.locate_dofs_topological(Vc, fdim, boundary_facets))

problem_c = LinearProblem(a_c, L_c, bcs=[bc_c],
                          petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                          petsc_options_prefix="tracer_mms_")
ch = problem_c.solve()

# Compute L2 errors
# Use higher‑order quadrature by projecting exact solutions to a higher‑order space
V_quad = fem.functionspace(domain, ("Lagrange", degree+2))
u_exact_quad = fem.Function(V_quad)
u_exact_quad.interpolate(lambda x: (np.sin(np.pi*x[0])*np.cos(np.pi*x[1]),
                                    -np.cos(np.pi*x[0])*np.sin(np.pi*x[1])))
c_exact_quad = fem.Function(V_quad)
c_exact_quad.interpolate(lambda x: np.cos(np.pi*x[0])*np.sin(np.pi*x[1]))

error_u = uh - u_exact_quad
error_c = ch - c_exact_quad

# Assemble L2 norms
L2_error_u = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(fem.form(inner(error_u, error_u)*dx)), op=MPI.SUM))
L2_error_c = np.sqrt(domain.comm.allreduce(fem.assemble_scalar(fem.form(error_c**2*dx)), op=MPI.SUM))

if MPI.COMM_WORLD.rank == 0:
    print(f"L2 error velocity: {L2_error_u:.2e}")
    print(f"L2 error tracer:   {L2_error_c:.2e}")

# Optional: convergence study (uncomment to loop over mesh refinements)
# You could add a loop over nx = [10,20,40,80] and store errors to compute rates.