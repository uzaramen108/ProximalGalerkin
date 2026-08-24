"""
Solve obstacle problem with Proximal Galerkin, Galahad, and IPOPT and compare the results

Author: Jørgen S. Dokken
SPDX-License-Identifier: MIT
"""

import argparse
from pathlib import Path
import time
import dolfinx
import pandas as pd
import numpy as np
from obstacle_ipopt_galahad import ObstacleProblem, setup_problem
from obstacle_pg import solve_problem
from obstacle_snes import snes_solve

from lvpp.optimization import galahad_solver, ipopt_solver

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Solve the obstacle problem on a unit square using Galahad.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--path",
        "-P",
        dest="infile",
        type=Path,
        default="./meshes/disk_3.xdmf",
        help="Path to infile",
    )
    parser.add_argument(
        "--results",
        "-O",
        dest="result_dir",
        type=Path,
        default=Path("results"),
        help="Path to results ",
    )
    max_iter = 500
    tol = 1e-4
    args = parser.parse_args()

    args.result_dir.mkdir(parents=True, exist_ok=True)

    mesh_stem = args.infile.stem.lower()
    if "fine" in mesh_stem:
        mesh_density = "fine"
    elif "medium" in mesh_stem:
        mesh_density = "medium"
    elif "coarse" in mesh_stem:
        mesh_density = "coarse"
    else:
        mesh_density = mesh_stem

    # Set up problem matrices. initial guess and bounds
    problem = setup_problem(args.infile)
    S_, M_, f_, bounds_ = setup_problem(args.infile)

    bounds = tuple(b.x.array for b in bounds_)

    problem = ObstacleProblem(S_.copy(), M_.copy(), f_.x.array)
    V = f_.function_space
    mesh = V.mesh
    degree = mesh.geometry.cmap.degree
    V_out = dolfinx.fem.functionspace(mesh, ("Lagrange", degree))
    mesh_dof = V.dofmap.index_map.size_global
    lower_bound_func = bounds_[0]

    # ==========================================================
    # ★ 공통 CSV 저장 함수 ("진짜" 기하학적 Feasibility 반영)
    # ==========================================================
    def save_csv(solver_name, iters, sol_func, filename_prefix):
        import ufl
        from mpi4py import MPI
        import numpy as np

        # 1. Final Energy 계산 (기존과 동일)
        final_energy = problem.objective(sol_func.x.array)

        current_mesh = sol_func.function_space.mesh
        
        degree_exact = 4
        V_exact = dolfinx.fem.functionspace(current_mesh, ("Lagrange", degree_exact))
        phi_exact = dolfinx.fem.Function(V_exact)
        
        def phi_set_exact(x):
            phi_vals = np.full_like(x[0], -10.0) 
            R = 0.02        
            L = 0.2      
            Z_top = -0.02   
            Z_center = Z_top - R  
            
            dx = np.abs(x[0] - np.round(x[0] / L) * L) 
            dy = np.abs(x[1] - np.round(x[1] / L) * L) 
            
            mask_y_pipe = dx <= R
            mask_x_pipe = dy <= R
            
            h_y_pipe = np.full_like(x[0], -10.0)
            h_y_pipe[mask_y_pipe] = Z_center + np.sqrt(R**2 - dx[mask_y_pipe]**2)
            
            h_x_pipe = np.full_like(x[0], -10.0)
            h_x_pipe[mask_x_pipe] = Z_center + np.sqrt(R**2 - dy[mask_x_pipe]**2)
            
            phi_vals = np.maximum(phi_vals, h_y_pipe)
            phi_vals = np.maximum(phi_vals, h_x_pipe)
            return phi_vals

        # 고해상도 공간에 진짜 곡면 매핑 (Interpolation)
        phi_exact.interpolate(phi_set_exact)

        # 3. 진짜 곡면(phi_exact)을 기준으로 침범량(Feasibility) 적분
        import basix

        quadrature_degree = 6
        Qe = basix.ufl.quadrature_element(
            current_mesh.topology.cell_name(), degree=quadrature_degree
        )
        Vq = dolfinx.fem.functionspace(current_mesh, Qe)
        phi_q = dolfinx.fem.Function(Vq)
        phi_q.interpolate(phi_set_exact)   # 적분점에서 직접 평가

        dx_q = ufl.Measure("dx", domain=current_mesh,
                        metadata={"quadrature_degree": quadrature_degree})
        feas_form = dolfinx.fem.form(
            ufl.conditional(
                ufl.lt(sol_func, phi_q),
                phi_q - sol_func,
                dolfinx.default_scalar_type(0.0)
            ) * dx_q
        )
        final_feasibility = current_mesh.comm.allreduce(
            dolfinx.fem.assemble_scalar(feas_form), op=MPI.SUM
        )
        
        results_data = {
            "Solver": [solver_name],
            "Mesh_DOF": [mesh_dof],
            "Total_Iterations": [iters],
            "Final_Energy": [final_energy],
            "Final_Feasibility": [final_feasibility]
        }
        
        csv_filename = args.result_dir / f"solver_comparison_{filename_prefix}_{mesh_dof}_results.csv"
        df_new = pd.DataFrame(results_data)
        if csv_filename.exists():
            df_new.to_csv(csv_filename, mode='a', header=False, index=False, float_format='%.15e')
        else:
            df_new.to_csv(csv_filename, mode='w', header=True, index=False, float_format='%.15e')
        print(f"✅ [{solver_name}] 진짜 곡면 기준 CSV 저장 완료: {csv_filename}")
    # ==========================================================
    '''
    # Solve with Galahad
    x_g = dolfinx.fem.Function(V, name="galahad")
    x_g.x.array[:] = 0.0

    start_time = time.perf_counter()
    x_galahad, num_galahad_iterations = galahad_solver(
        problem,
        x_g.x.array.copy(),
        bounds,
        max_iter=max_iter,
        use_hessian=True,
        tol=tol,
    )
    galahad_time = time.perf_counter() - start_time

    x_g.x.array[:] = x_galahad
    x_g_out = dolfinx.fem.Function(V_out, name="ipopt")
    x_g_out.interpolate(x_g)
    with dolfinx.io.VTXWriter(
        V.mesh.comm, args.result_dir / f"{args.infile.stem}_galahad.bp", [x_g_out]
    ) as bp:
        bp.write(0.0)

    # ★ Galahad CSV 자동 저장 호출
    save_csv("Galahad", num_galahad_iterations, x_g, "galahad")
    # ==========================================================
    # ★ 추가: GALAHAD Dual Variable (Contact Pressure) 계산 및 저장
    # ==========================================================
    # problem 객체의 gradient 함수를 이용해 잔차 계산 후 음수 절사(Truncation)
    dual_vec_g = problem.gradient(x_galahad)
    dual_vec_g_trunc = np.maximum(dual_vec_g, 0.0)
    
    dual_func_g = dolfinx.fem.Function(V, name="contact_pressure")
    dual_func_g.x.array[:] = dual_vec_g_trunc
    
    # Paraview 호환성을 위해 V_out(Geometry 공간)으로 보간
    dual_func_g_out = dolfinx.fem.Function(V_out, name="contact_pressure")
    dual_func_g_out.interpolate(dual_func_g)

    dual_bp_filename_g = args.result_dir / f"{args.infile.stem}_galahad_dual.bp"
    with dolfinx.io.VTXWriter(V.mesh.comm, dual_bp_filename_g, [dual_func_g_out]) as bp:
        bp.write(0.0)
    print(f"✅ GALAHAD Dual (Contact Pressure) saved to: {dual_bp_filename_g}")
    # ==========================================================

    # Solve with llvp (first order)
    start_time = time.perf_counter()
    u_lvpp, max_it = solve_problem(
        args.infile,
        1,
        maximum_number_of_outer_loop_iterations=max_iter,
        alpha_scheme="double_exponential", # double_exponential에서 수정
        alpha_max=1e2,
        tol_exit=tol,
    )
    lvpp_1st_time = time.perf_counter() - start_time
    mesh = u_lvpp.function_space.mesh
    degree = mesh.geometry.cmap.degree
    V_out = dolfinx.fem.functionspace(mesh, ("Lagrange", degree))
    u_out = dolfinx.fem.Function(V_out, name="llvp")
    u_out.interpolate(u_lvpp.sub(0))
    with dolfinx.io.VTXWriter(
        mesh.comm, args.result_dir / f"{args.infile.stem}_llvp_first_order.bp", [u_out]
    ) as bp:
        bp.write(0.0)

    # Solve with llvp (second order)
    start_time = time.perf_counter()
    u_lvpp_2, max_it_2 = solve_problem(
        args.infile,
        2,
        maximum_number_of_outer_loop_iterations=max_iter,
        alpha_scheme="double_exponential", # double_exponential에서 수정
        alpha_max=1e2,
        tol_exit=tol,
    )
    lvpp_2nd_time = time.perf_counter() - start_time
    u_out = u_lvpp_2.sub(0).collapse()
    with dolfinx.io.VTXWriter(
        u_out.function_space.mesh.comm,
        args.result_dir / f"{args.infile.stem}_llvp_second_order.bp",
        [u_out],
    ) as bp:
        bp.write(0.0)

    with dolfinx.io.VTXWriter(
        mesh.comm, args.result_dir / f"{args.infile.stem}_obstacle.bp", [bounds_[0]]
    ) as bp:
        bp.write(0.0)

    # Solve with IPOPT (With hessian)
    ipopt_iteration_count = {}
    ipopt_times = {}
    for with_hessian in [True, False]:
        x_i = dolfinx.fem.Function(V, name="ipopt")
        x_i.x.array[:] = 0.0
        start_time = time.perf_counter()
        x_ipopt = ipopt_solver(
            problem,
            x_i.x.array.copy(),
            bounds,
            max_iter=max_iter,
            tol=1e-2 * tol,
            activate_hessian=with_hessian,
        )
        ipopt_times[with_hessian] = time.perf_counter() - start_time
        ipopt_iteration_count[with_hessian] = problem.total_iteration_count
        x_i.x.array[:] = x_ipopt

        # Output on geometry space

        x_i_out = dolfinx.fem.Function(V_out, name="ipopt")
        x_i_out.interpolate(x_i)
        with dolfinx.io.VTXWriter(
            mesh.comm,
            args.result_dir / f"{args.infile.stem}_ipopt_hessian_{with_hessian}.bp",
            [x_i_out],
        ) as bp:
            bp.write(0.0)

        # ★ IPOPT CSV 자동 저장 호출 (Hessian True/False 알아서 이름 쪼개짐)
        save_csv(f"IPOPT (Hessian={with_hessian})", problem.total_iteration_count, x_i, f"ipopt_hessian_{with_hessian}")
        # ==========================================================
        # ★ 추가: IPOPT Dual Variable (Contact Pressure) 계산 및 저장
        # ==========================================================
        dual_vec_i = problem.gradient(x_ipopt)
        dual_vec_i_trunc = np.maximum(dual_vec_i, 0.0)
        
        dual_func_i = dolfinx.fem.Function(V, name="contact_pressure")
        dual_func_i.x.array[:] = dual_vec_i_trunc
        
        # Paraview 호환성을 위해 V_out(Geometry 공간)으로 보간
        dual_func_i_out = dolfinx.fem.Function(V_out, name="contact_pressure")
        dual_func_i_out.interpolate(dual_func_i)

        dual_bp_filename_i = args.result_dir / f"{args.infile.stem}_ipopt_hessian_{with_hessian}_dual.bp"
        with dolfinx.io.VTXWriter(mesh.comm, dual_bp_filename_i, [dual_func_i_out]) as bp:
            bp.write(0.0)
        print(f"✅ IPOPT(Hessian={with_hessian}) Dual (Contact Pressure) saved to: {dual_bp_filename_i}")
        # ==========================================================
        
    # --- 시간 로그 저장 ---
    mesh_stem = args.infile.stem.lower()
    if "fine" in mesh_stem:
        mesh_density = "fine"
    elif "medium" in mesh_stem:
        mesh_density = "medium"
    elif "coarse" in mesh_stem:
        mesh_density = "coarse"
    else:
        mesh_density = mesh_stem  # 기본값

    # --- 텍스트 파일로 시간 로그 저장 ---
    log_filename = args.result_dir / f"time_log_{mesh_density}.txt"
    
    with open(log_filename, "w", encoding="utf-8") as f:
        f.write(f"--- Solver Execution Time Log (Mesh: {mesh_density}) ---\n")
        f.write(f"Galahad Time: {galahad_time:.4f} seconds\n")
        f.write(f"LVPP (1st order) Time: {lvpp_1st_time:.4f} seconds\n")
        f.write(f"LVPP (2nd order) Time: {lvpp_2nd_time:.4f} seconds\n")
        f.write(f"IPOPT (with Hessian) Time: {ipopt_times[True]:.4f} seconds\n")
        f.write(f"IPOPT (without Hessian) Time: {ipopt_times[False]:.4f} seconds\n")

    print(f"\n✅ Time log saved successfully to: {log_filename}")
    '''
    # Solve with SNES
    start_time = time.perf_counter()
    u_snes, num_snes_iterations = snes_solve(
        args.infile,
        snes_options={
            "snes_type": "vinewtonssls",
            "snes_monitor": None,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
            "snes_error_if_not_converged": True,
            "ksp_error_if_not_converged": True,
            "snes_linesearch_type": "bt",
        },
    )
    snes_time = time.perf_counter() - start_time
    u_snes.name = "snes"
    with dolfinx.io.VTXWriter(
        mesh.comm,
        args.result_dir / f"{args.infile.stem}_snes.bp",
        [u_snes],
    ) as bp:
        bp.write(0.0)

    print(
        np.min(
            mesh.h(
                mesh.topology.dim, np.arange(mesh.topology.index_map(mesh.topology.dim).size_local)
            )
        )
    )

    # --- 시간 로그 저장 ---
    mesh_stem = args.infile.stem.lower()
    if "fine" in mesh_stem:
        mesh_density = "fine"
    elif "medium" in mesh_stem:
        mesh_density = "medium"
    elif "coarse" in mesh_stem:
        mesh_density = "coarse"
    else:
        mesh_density = mesh_stem  # 기본값

    # --- 텍스트 파일로 시간 로그 저장 ---
    log_filename = args.result_dir / f"time_log_{mesh_density}.txt"
    
    with open(log_filename, "w", encoding="utf-8") as f:
        f.write(f"--- Solver Execution Time Log (Mesh: {mesh_density}) ---\n")
        '''
        f.write(f"Galahad Time: {galahad_time:.4f} seconds\n")
        f.write(f"LVPP (1st order) Time: {lvpp_1st_time:.4f} seconds\n")
        f.write(f"LVPP (2nd order) Time: {lvpp_2nd_time:.4f} seconds\n")
        f.write(f"IPOPT (with Hessian) Time: {ipopt_times[True]:.4f} seconds\n")
        f.write(f"IPOPT (without Hessian) Time: {ipopt_times[False]:.4f} seconds\n")
        '''
        f.write(f"SNES Time: {snes_time:.4f} seconds\n")

    print(f"\n✅ Time log saved successfully to: {log_filename}")
    '''
    print(f"{args.infile} Galahad iterations: {num_galahad_iterations}")
    print(f"{args.infile} llvp iterations: (P=1) {max_it}")
    print(f"{args.infile} llvp iterations: (P=2) {max_it_2}")
    print(f"{args.infile} Ipopt iterations: (With hessian) {ipopt_iteration_count[True]}")
    print(f"{args.infile} Ipopt iterations: (Without hessian) {ipopt_iteration_count[False]}")
    '''
    print(f"{args.infile} SNES iterations: {num_snes_iterations}")