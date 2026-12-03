| Model | n | Variables | JuMP cached | JuMP direct | JuMP direct + GenOpt | JuMPy.HiGHS | Python / grouped Julia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LQCP | 100 | 10,301 | 89.3 ms | 81.1 ms | 61.1 ms | **55.3 ms** | 0.91× |
| LQCP | 250 | 63,251 | 357.2 ms | 219.9 ms | 101.7 ms | **99.2 ms** | 0.97× |
| LQCP | 500 | 251,501 | 1,404.1 ms | 995.5 ms | 452.7 ms | **397.3 ms** | 0.88× |
| LQCP | 1000 | 1,003,001 | 6,524.7 ms | 4,349.9 ms | 1,628.0 ms | **1,523.5 ms** | 0.94× |
