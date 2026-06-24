import casadi as ca
import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 100  # number of control intervals
T = 100  # Time horizon [s]
dt = T / N
m0 = 500000  # start mass [kg]
yT = 100000  # final height [m]
g = 9.81  # gravity 9.81 [m/s^2]
alpha = 1 / (300 * g)  # kg/(N*s)

# Normalization factors
if True:
    y_nom = 1e5
    v_nom = 2000
    m_nom = 300e3
    x_nom = np.array([[y_nom], [v_nom], [m_nom]])
    u_nom = 1e8
else:
    y_nom = 1
    v_nom = 1
    m_nom = 1
    x_nom = np.array([[y_nom], [v_nom], [m_nom]])
    u_nom = 1

# Create optimization problem
opti = ca.Opti()

# Decision variables [height; velocity; mass]
x = ca.repmat(x_nom, 1, N+1) * opti.variable(3, N+1)
y = x[0, :]  # height
v = x[1, :]  # velocity
m = x[2, :]  # mass
u = u_nom * opti.variable(1, N)  # Control vector

# Rocket dynamics
def rocket_ode(x, u):
    return ca.vertcat(
        x[1],              # dy/dt = v
        u / x[2] - g,      # dv/dt = u/m - g
        -alpha * u         # dm/dt = -alpha*u
    )

# Dynamic constraints
for k in range(N):
    x_next = x[:, k] + rocket_ode(x[:, k], u[k]) * dt
    opti.subject_to(x[:, k+1] / x_nom == x_next / x_nom)

# Boundary conditions
opti.subject_to(x[:, 0] / x_nom == ca.vertcat(0, 0, m0) / x_nom)
opti.subject_to(y[N] / y_nom == yT / y_nom)

# Path constraints
opti.subject_to(m / m_nom >= 0)  # Mass must be positive
opti.subject_to(u / u_nom >= 0)  # Control must remain positive

opti.subject_to(u / u_nom <= 1e8 / u_nom)  # Control must remain positive

# Objective: minimize fuel consumption
opti.minimize((m[0] - m[N]) / m_nom)

# Initial guess
opti.set_initial(x[2, :], 100000)  # Initial guess for mass

# Callback to track convergence
iteration_data = {'iter': [], 'obj': [], 'x_vals': [], 'g_vals': [], 'lam_g_vals': [], 'inf_pr': [], 'inf_du': []}

def convergence_callback(i):
    try:
        iteration_data['iter'].append(len(iteration_data['iter']))
        iteration_data['obj'].append(opti.debug.value(opti.f))
        iteration_data['x_vals'].append(opti.debug.value(x))
        
        # Get constraint values (primal feasibility measure)
        g = opti.debug.value(opti.g)
        iteration_data['g_vals'].append(np.linalg.norm(g))
        
        # Get dual variables (dual feasibility measure)
        lam_g = opti.debug.value(opti.lam_g)
        iteration_data['lam_g_vals'].append(np.linalg.norm(lam_g))

        iteration_data['inf_pr'].append(opti.debug.value(opti.g))  # Primal infeasibility
        iteration_data['inf_du'].append(opti.debug.value(opti.lam_g))
    except:
        pass

opti.callback(convergence_callback)

# Solver options
p_opts = {}
s_opts = {
    'nlp_scaling_method': 'none',
    # 'nlp_scaling_method': 'gradient-based',
    'print_level': 3,
    'tol': 1e-6
}
opti.solver('ipopt', p_opts, s_opts)

# Solve
print("Solving the optimization problem...")
sol = opti.solve()

# Extract convergence data from solver stats
stats = opti.stats()
# iteration_data = {
#     'iter': list(range(stats['iter_count'])),
#     'success': stats['success'],
#     'return_status': stats['return_status']
# }

# Extract solution
y_sol = sol.value(y)
v_sol = sol.value(v)
m_sol = sol.value(m)
u_sol = sol.value(u)

# Print results
print(f"\nOptimal fuel consumption: {m_sol[0] - m_sol[-1]:.2f} kg")
print(f"Final mass: {m_sol[-1]:.2f} kg")
print(f"Final height: {y_sol[-1]:.2f} m")
print(f"Final velocity: {v_sol[-1]:.2f} m/s")

# Print solver statistics
print(f"\nSolver status: {stats['return_status']}")
print(f"Number of iterations: {stats['iter_count']}")
print(f"Success: {stats['success']}")

# Plot results
time = np.linspace(0, T, N+1)
time_control = np.linspace(0, T-dt/2, N)

# Create figure with convergence plots
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# State and control plots
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(time, y_sol)
ax1.set_xlabel('Time [s]')
ax1.set_ylabel('Height [m]')
ax1.set_title('Height vs Time')
ax1.grid(True)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(time, v_sol)
ax2.set_xlabel('Time [s]')
ax2.set_ylabel('Velocity [m/s]')
ax2.set_title('Velocity vs Time')
ax2.grid(True)

ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(time, m_sol)
ax3.set_xlabel('Time [s]')
ax3.set_ylabel('Mass [kg]')
ax3.set_title('Mass vs Time')
ax3.grid(True)

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(time_control, u_sol)
ax4.set_xlabel('Time [s]')
ax4.set_ylabel('Thrust [N]')
ax4.set_title('Control (Thrust) vs Time')
ax4.grid(True)

# Convergence plots
if len(iteration_data['iter']) > 0:
    ax5 = fig.add_subplot(gs[0, 2])
    ax5.semilogy(iteration_data['iter'], iteration_data['obj'])
    ax5.set_xlabel('Iteration')
    ax5.set_ylabel('Objective Value')
    ax5.set_title('Objective Convergence')
    ax5.grid(True)
    
    # Plot mass trajectory evolution
    ax6 = fig.add_subplot(gs[1, 2])
    for i in range(0, len(iteration_data['iter']), max(1, len(iteration_data['iter'])//10)):
        alpha = 0.3 + 0.7 * (i / len(iteration_data['iter']))
        ax6.plot(time, iteration_data['x_vals'][i][2, :], alpha=alpha, 
                label=f'Iter {i}' if i % max(1, len(iteration_data['iter'])//3) == 0 else '')
    ax6.set_xlabel('Time [s]')
    ax6.set_ylabel('Mass [kg]')
    ax6.set_title('Mass Trajectory Evolution')
    ax6.legend()
    ax6.grid(True)
    
    # Objective improvement
    ax7 = fig.add_subplot(gs[2, :])
    obj_improvement = np.array(iteration_data['obj'])
    # obj_improvement = (obj_improvement[0] - obj_improvement) / obj_improvement[0] * 100
    ax7.plot(iteration_data['iter'], obj_improvement, 'b-', linewidth=2)
    ax7.set_xlabel('Iteration')
    ax7.set_ylabel('Objective Improvement [%]')
    ax7.set_title('Relative Objective Improvement')
    ax7.grid(True)
    
    print(f"\nConvergence data captured: {len(iteration_data['iter'])} iterations")
else:
    print("\nNo convergence data captured (callback may not have been triggered)")

plt.tight_layout()

plt.figure()

plt.semilogy(sol.stats()["iterations"]["inf_du"])
plt.semilogy(sol.stats()["iterations"]["inf_pr"])

plt.show()