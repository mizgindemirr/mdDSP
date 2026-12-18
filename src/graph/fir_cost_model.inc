// Weighted least-squares fit (weights 1/t^2, as calibrate_fir_cost_model) to
// the idle-machine grid docs/performance/data/phase5_fir_crossover.txt on the
// reference machine (Ryzen 9 7900, AVX2). Regenerate on an idle machine with
// mddsp_phase5_benchmark fir-crossover --write-model <path>.
// {direct_base, direct_per_tap, os_base, os_per_point} for float32, float64
{1.36447499676977, 0.020063653950790395, 1.1454297985502242, 0.24138138809113241},
{1.1107023402338407, 0.039994112075128471, 1.0109549731047496, 0.30345208220813863},
