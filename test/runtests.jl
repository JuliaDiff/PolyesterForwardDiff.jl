println("Starting tests with $(Threads.nthreads()) threads out of `Sys.CPU_THREADS = $(Sys.CPU_THREADS)`...")
using Polyester, PolyesterForwardDiff, Test, ForwardDiff

x = randn(800);
dxref = similar(x);
dx = similar(x);
f(x) = -sum(sum ∘ sincos, x)
println("Running threaded ForwardDiff test...")
PolyesterForwardDiff.threaded_gradient!(f, dx, x, ForwardDiff.Chunk(8));
ForwardDiff.gradient!(dxref, f, x, ForwardDiff.GradientConfig(f, x, ForwardDiff.Chunk(8), nothing));
@test dx == dxref

dx .= NaN;
batch((length(x), max(1,Threads.nthreads()>>1), 2), dx, x) do (dx,x), start, stop
    PolyesterForwardDiff.threaded_gradient!(f, view(dx, start%Int:stop%Int), view(x, start%Int:stop%Int), ForwardDiff.Chunk(8))
end;
@test dx ≈ dxref

dxref = similar(x, 100, 800);
dx = similar(dxref);
yref = similar(x, 100);
y = similar(x, 100);
A = randn(100, 800);
g!(y, x) = (y .= A*x)
g(x) = A*x

PolyesterForwardDiff.threaded_jacobian!(g, dx, x, ForwardDiff.Chunk(8));
ForwardDiff.jacobian!(dxref, g, x, ForwardDiff.JacobianConfig(g, x, ForwardDiff.Chunk(8), nothing));
@test dx ≈ dxref
PolyesterForwardDiff.threaded_jacobian!(g, dx, x, ForwardDiff.Chunk(8),Val{true}());
@test dx ≈ dxref

PolyesterForwardDiff.threaded_jacobian!(g!, y, dx, x, ForwardDiff.Chunk(8));
ForwardDiff.jacobian!(dxref, g!, yref, x, ForwardDiff.JacobianConfig(g!, yref, x, ForwardDiff.Chunk(8), nothing));
@test dx ≈ dxref
@test y ≈ yref
PolyesterForwardDiff.threaded_jacobian!(g!, y, dx, x, ForwardDiff.Chunk(8),Val{true}());
@test dx ≈ dxref
@test y ≈ yref


X = randn(10,80);
dXref = similar(X);
dX = similar(X);
ForwardDiff.gradient!(dXref, f, X, ForwardDiff.GradientConfig(f, X, ForwardDiff.Chunk(8), nothing));
PolyesterForwardDiff.threaded_gradient!(f, dX, X, ForwardDiff.Chunk(8));

@test dX ≈ dXref

@testset "closures capturing data" begin
    make_loss(obs) = p -> sum(abs2, p .- obs) + sum(sum ∘ sincos, p)
    xc = randn(803)
    fc = make_loss(randn(803))
    @test !Base.issingletontype(typeof(fc))
    dxc = similar(xc)
    ref = ForwardDiff.gradient(fc, xc)
    for check in (Val{false}(), Val{true}())
        for _ in 1:50
            dxc .= NaN
            val = PolyesterForwardDiff.threaded_gradient!(fc, dxc, xc, ForwardDiff.Chunk(8), check)
            @test dxc ≈ ref
            @test val ≈ fc(xc)
        end
    end

    B = randn(100, 803)
    hc = let B = B; x -> B * x; end
    hc! = let B = B; (y, x) -> (y .= B * x); end
    Jref = ForwardDiff.jacobian(hc, xc)
    J = similar(Jref); yc = similar(xc, 100)
    for check in (Val{false}(), Val{true}())
        J .= NaN
        PolyesterForwardDiff.threaded_jacobian!(hc, J, xc, ForwardDiff.Chunk(8), check)
        @test J ≈ Jref
        J .= NaN; yc .= NaN
        PolyesterForwardDiff.threaded_jacobian!(hc!, yc, J, xc, ForwardDiff.Chunk(8), check)
        @test J ≈ Jref
        @test yc ≈ B * xc
    end
end

struct CallableWeights <: DenseVector{Float64}
    data::Vector{Float64}
end
Base.size(w::CallableWeights) = size(w.data)
Base.IndexStyle(::Type{CallableWeights}) = IndexLinear()
Base.getindex(w::CallableWeights, i::Int) = w.data[i]
Base.strides(w::CallableWeights) = strides(w.data)
Base.unsafe_convert(::Type{Ptr{Float64}}, w::CallableWeights) =
    Base.unsafe_convert(Ptr{Float64}, w.data)
(w::CallableWeights)(x) = sum(w.data .* x .^ 2)

struct CallableLinear <: DenseVector{Float64}
    data::Vector{Float64}
end
Base.size(w::CallableLinear) = size(w.data)
Base.IndexStyle(::Type{CallableLinear}) = IndexLinear()
Base.getindex(w::CallableLinear, i::Int) = w.data[i]
Base.strides(w::CallableLinear) = strides(w.data)
Base.unsafe_convert(::Type{Ptr{Float64}}, w::CallableLinear) =
    Base.unsafe_convert(Ptr{Float64}, w.data)
(w::CallableLinear)(x) = w.data .* x
(w::CallableLinear)(y, x) = (y .= w.data .* x)

@testset "callable dense arrays" begin
    xw = Float64.(1:41)
    w = CallableWeights(fill(3.0, length(xw)))
    wl = CallableLinear(fill(3.0, length(xw)))
    dxw = similar(xw)
    Jw = similar(xw, length(xw), length(xw))
    yw = similar(xw)
    Jexp = [i == j ? 3.0 : 0.0 for i in eachindex(xw), j in eachindex(xw)]

    for check in (Val{false}(), Val{true}())
        dxw .= NaN
        val = PolyesterForwardDiff.threaded_gradient!(w, dxw, xw, ForwardDiff.Chunk{8}(), check)
        @test val == 3 * sum(abs2, xw)
        @test dxw == 6 .* xw

        Jw .= NaN
        PolyesterForwardDiff.threaded_jacobian!(wl, Jw, xw, ForwardDiff.Chunk{8}(), check)
        @test Jw == Jexp

        Jw .= NaN
        yw .= NaN
        PolyesterForwardDiff.threaded_jacobian!(wl, yw, Jw, xw, ForwardDiff.Chunk{8}(), check)
        @test Jw == Jexp
        @test yw == 3 .* xw
    end
end
