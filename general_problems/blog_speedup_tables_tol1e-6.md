<figure>
<img src="{{ site.url }}/assets/opt-scaling/scaling_heatmap.png" style="width:100%; padding:5px">
<figcaption>Iteration-count speedup from the full scaling recipe (unscaled → var+row+cost), per problem × solver. Green = scaling helps, red = it hurts; “req.” = the unscaled problem never converges (so any scaled result is an unbounded win); ✗ = no convergence even when scaled. First-order solvers (OSQP) need scaling badly; the KKT-factorizing solvers (Clarabel, IPOPT) are far more robust to it.</figcaption>
</figure>

<details class="results-details" markdown="1">
<summary>Solve time — full numbers per solver &amp; scaling config (tol=1e-6)</summary>

<table class="results-table">
<thead>
<tr><th></th><th colspan="4">OSQP (ms)</th><th colspan="4" class="sol-sep">Clarabel (ms)</th><th colspan="4" class="sol-sep">IPOPT (ms)</th></tr>
<tr><th>Problem</th><th>unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th><th class="sol-sep">unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th><th class="sol-sep">unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th></tr>
</thead>
<tbody>
<tr><td>Quadratic program</td><td>0.7</td><td>0.6 (1.1×)</td><td>0.6 (1.1×)</td><td>—</td><td class="sol-sep">0.1</td><td><strong>0.0 (1.2×)</strong></td><td>0.1 (1.2×)</td><td>—</td><td class="sol-sep">16</td><td>15 (1.1×)</td><td>14 (1.1×)</td><td>—</td></tr>
<tr><td>Constrained control (single-step OCP)</td><td>0.7</td><td>0.8 (1.0×)</td><td><strong>0.7 (1.1×)</strong></td><td>0.7 (1.1×)</td><td class="sol-sep">1.8</td><td>1.8 (1.0×)</td><td>1.7 (1.0×)</td><td>1.7 (1.1×)</td><td class="sol-sep">19</td><td>18 (1.1×)</td><td>18 (1.1×)</td><td>18 (1.1×)</td></tr>
<tr><td>MPC (double integrator)</td><td>7961</td><td>8339 (1.0×)</td><td>153 (52.0×)</td><td><strong>133 (59.9×)</strong></td><td class="sol-sep">158</td><td>159 (1.0×)</td><td>149 (1.1×)</td><td>146 (1.1×)</td><td class="sol-sep">1126</td><td>1005 (1.1×)</td><td>734 (1.5×)</td><td>808 (1.4×)</td></tr>
<tr><td>Robot arm trajectory (energy min.)</td><td>—</td><td>—</td><td>2490</td><td>339</td><td class="sol-sep">554</td><td>289 (1.9×)</td><td><strong>244 (2.3×)</strong></td><td>342 (1.6×)</td><td class="sol-sep">3916</td><td>3920 (1.0×)</td><td>1426 (2.7×)</td><td>909 (4.3×)</td></tr>
<tr><td>MPCC with a masspoint</td><td>—</td><td>—</td><td>1654</td><td>4640</td><td class="sol-sep">419</td><td><strong>411 (1.0×)</strong></td><td>513 (0.8×)</td><td>609 (0.7×)</td><td class="sol-sep">4527</td><td>3674 (1.2×)</td><td>4482 (1.0×)</td><td>3935 (1.2×)</td></tr>
<tr><td>MPCC with a racecar</td><td>4135</td><td>4875 (0.8×)</td><td>1651 (2.5×)</td><td>1541 (2.7×)</td><td class="sol-sep">139</td><td>201 (0.7×)</td><td>162 (0.9×)</td><td><strong>138 (1.0×)</strong></td><td class="sol-sep">5753</td><td>10587 (0.5×)</td><td>6468 (0.9×)</td><td>5319 (1.1×)</td></tr>
<tr><td>Apollo lander</td><td>—</td><td>—</td><td>—</td><td>—</td><td class="sol-sep">344</td><td>368 (0.9×)</td><td><strong>291 (1.2×)</strong></td><td>298 (1.2×)</td><td class="sol-sep">730</td><td>971 (0.8×)</td><td>321 (2.3×)</td><td>514 (1.4×)</td></tr>
<tr><td>Landing a rocket</td><td>—</td><td>—</td><td>322</td><td>354</td><td class="sol-sep">235</td><td>248 (0.9×)</td><td>334 (0.7×)</td><td>551 (0.4×)</td><td class="sol-sep">264</td><td>286 (0.9×)</td><td>329 (0.8×)</td><td><strong>225 (1.2×)</strong></td></tr>
</tbody>
</table>

<p class="results-legend">Each solver: unscaled absolute, then col-/full-scaled = scaled value with the speedup (unscaled/scaled) in parens — &gt;1 helps, &lt;1 hurts.  col-scaled = column/variable scaling, full-scaled = var+row+cost; internal = the solver's own built-in scaling (OSQP Ruiz / Clarabel-IPOPT equilibration), no manual scaling.  Times are wall-clock (perf_counter) around the solve, measured identically for every solver — problem pre-built, warm, best of 3 (so IPOPT, an NLP solver invoked via casadi, is compared on the same footing rather than by its lean internal counter).  Where the unscaled solve did not converge, no speedup is shown (no valid baseline).  Bold = fastest solver on that problem.  — = did not converge / not applicable; &lt;0.1 = solved but too fast to time.</p>
</details>

<details class="results-details" markdown="1">
<summary>Iteration counts — full numbers per solver &amp; scaling config (tol=1e-6)</summary>

<table class="results-table">
<thead>
<tr><th></th><th colspan="4">OSQP</th><th colspan="4" class="sol-sep">Clarabel</th><th colspan="4" class="sol-sep">IPOPT</th></tr>
<tr><th>Problem</th><th>unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th><th class="sol-sep">unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th><th class="sol-sep">unscaled</th><th>internal</th><th>col-scaled</th><th>full-scaled</th></tr>
</thead>
<tbody>
<tr><td>Quadratic program</td><td>81</td><td>30 (2.7×)</td><td>81 (1.0×)</td><td>—</td><td class="sol-sep">9</td><td>6 (1.5×)</td><td>8 (1.1×)</td><td>—</td><td class="sol-sep">7</td><td>7 (1.0×)</td><td>7 (1.0×)</td><td>—</td></tr>
<tr><td>Constrained control (single-step OCP)</td><td>58</td><td>58 (1.0×)</td><td>27 (2.1×)</td><td>25 (2.3×)</td><td class="sol-sep">6</td><td>6 (1.0×)</td><td>4 (1.5×)</td><td>4 (1.5×)</td><td class="sol-sep">6</td><td>6 (1.0×)</td><td>5 (1.2×)</td><td>5 (1.2×)</td></tr>
<tr><td>MPC (double integrator)</td><td>37849</td><td>37849 (1.0×)</td><td>981 (38.6×)</td><td>849 (44.6×)</td><td class="sol-sep">12</td><td>12 (1.0×)</td><td>10 (1.2×)</td><td>11 (1.1×)</td><td class="sol-sep">14</td><td>14 (1.0×)</td><td>13 (1.1×)</td><td>10 (1.4×)</td></tr>
<tr><td>Robot arm trajectory (energy min.)</td><td>—</td><td>—</td><td>14278</td><td>149</td><td class="sol-sep">273</td><td>103 (2.7×)</td><td>50 (5.5×)</td><td>30 (9.1×)</td><td class="sol-sep">102</td><td>102 (1.0×)</td><td>24 (4.2×)</td><td>8 (12.8×)</td></tr>
<tr><td>MPCC with a masspoint</td><td>—</td><td>—</td><td>13471</td><td>21051</td><td class="sol-sep">70</td><td>95 (0.7×)</td><td>73 (1.0×)</td><td>63 (1.1×)</td><td class="sol-sep">184</td><td>150 (1.2×)</td><td>182 (1.0×)</td><td>144 (1.3×)</td></tr>
<tr><td>MPCC with a racecar</td><td>40892</td><td>43805 (0.9×)</td><td>24034 (1.7×)</td><td>20480 (2.0×)</td><td class="sol-sep">53</td><td>78 (0.7×)</td><td>63 (0.8×)</td><td>56 (0.9×)</td><td class="sol-sep">107</td><td>203 (0.5×)</td><td>122 (0.9×)</td><td>95 (1.1×)</td></tr>
<tr><td>Apollo lander</td><td>—</td><td>—</td><td>—</td><td>—</td><td class="sol-sep">162</td><td>106 (1.5×)</td><td>45 (3.6×)</td><td>58 (2.8×)</td><td class="sol-sep">55</td><td>55 (1.0×)</td><td>10 (5.5×)</td><td>12 (4.6×)</td></tr>
<tr><td>Landing a rocket</td><td>—</td><td>—</td><td>662</td><td>4401</td><td class="sol-sep">151</td><td>126 (1.2×)</td><td>20 (7.5×)</td><td>53 (2.8×)</td><td class="sol-sep">45</td><td>45 (1.0×)</td><td>22 (2.0×)</td><td>8 (5.6×)</td></tr>
</tbody>
</table>

<p class="results-legend">Each solver: unscaled absolute, then col-/full-scaled = scaled value with the speedup (unscaled/scaled) in parens — &gt;1 helps, &lt;1 hurts.  col-scaled = column/variable scaling, full-scaled = var+row+cost; internal = the solver's own built-in scaling (OSQP Ruiz / Clarabel-IPOPT equilibration), no manual scaling.  Times are wall-clock (perf_counter) around the solve, measured identically for every solver — problem pre-built, warm, best of 3 (so IPOPT, an NLP solver invoked via casadi, is compared on the same footing rather than by its lean internal counter).  Where the unscaled solve did not converge, no speedup is shown (no valid baseline).  Bold = fastest solver on that problem.  — = did not converge / not applicable; &lt;0.1 = solved but too fast to time.</p>
</details>
