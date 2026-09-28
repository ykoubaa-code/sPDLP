import Pkg
Pkg.activate(@__DIR__)
import FirstOrderLp
using Printf
using SparseArrays

instances_dir = joinpath(@__DIR__, "..", "benchmarking", "mittelmann")
files = sort(filter(f -> endswith(f, ".mps.gz"), readdir(instances_dir)))

open(joinpath(@__DIR__, "..", "instance_sizes.csv"), "w") do io
  println(io, "instance,n,m,nnz")
  for f in files
    name = replace(f, r"\.mps\.gz$" => "")
    path = joinpath(instances_dir, f)
    try
      lp = FirstOrderLp.qps_reader_to_standard_form(path, fixed_format = false)
      m, n = size(lp.constraint_matrix)
      nnz_count = SparseArrays.nnz(lp.constraint_matrix)
      println(io, "$name,$n,$m,$nnz_count")
      @printf("%-20s n=%d m=%d nnz=%d\n", name, n, m, nnz_count)
      flush(io)
    catch e
      println(io, "$name,ERROR,ERROR,ERROR")
      println("ERROR on $name: $e")
    end
  end
end
println("done")
