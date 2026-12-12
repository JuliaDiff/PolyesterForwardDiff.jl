module PolyesterForwardDiff

using Polyester
import ForwardDiff

const DiffResult = ForwardDiff.DiffResults.DiffResult

# ForwardDiff 1.4.4 split the zero-partials forms of `seed!` out under the name
# `seed_zero_partials!`. On older versions the equivalent forms of `seed!` write through to
# the end of the array rather than just the chunk, which is redundant but not incorrect.
if isdefined(ForwardDiff, :seed_zero_partials!)
    const seed_zero_partials! = ForwardDiff.seed_zero_partials!
else
    const seed_zero_partials! = ForwardDiff.seed!
end

function cld_fast(a::A,b::B) where {A,B}
    T = promote_type(A,B)
    cld_fast(a%T,b%T)
end
function cld_fast(n::T, d::T) where {T}
    x = Base.udiv_int(n, d)
    x += n != d*x
end

tag(check::Val{false},f,x) = nothing
tag(check::Val{true},f,x::AbstractArray{V}) where V = ForwardDiff.Tag(f, V)

store_val!(r::Base.RefValue{T}, x::T) where {T} = (r[] = x)
store_val!(r::Ptr{T}, x::T) where {T} = Base.unsafe_store!(r, x)

struct Callable{F}
    f::F
end

function evaluate_chunks!(f::F, (r,Δx,x), start, stop, ::ForwardDiff.Chunk{C}, check::Val{B}) where {F,C,B}
    Tag = tag(check, f, x)
    TagType = typeof(Tag)
    cfg = ForwardDiff.GradientConfig(f, x, ForwardDiff.Chunk{C}(), Tag)
    N = length(x)
    last_stop = cld_fast(N, C)
    is_last = last_stop == stop
    stop -= is_last

    xdual = cfg.duals
    seeds = cfg.seeds
    seed_zero_partials!(xdual, x)
    for c ∈ start:stop
        i = (c-1) * C + 1
        ForwardDiff.seed!(xdual, x, i, seeds)
        ydual = f(xdual)
        ForwardDiff.extract_gradient_chunk!(TagType, Δx, ydual, i, C)
        seed_zero_partials!(xdual, x, i)
    end
    if is_last
        lastchunksize = C + N - last_stop*C
        lastchunkindex = N - lastchunksize + 1
        ForwardDiff.seed!(xdual, x, lastchunkindex, seeds, lastchunksize)
        _ydual = f(xdual)
        ForwardDiff.extract_gradient_chunk!(TagType, Δx, _ydual, lastchunkindex, lastchunksize)
        store_val!(r, ForwardDiff.value(_ydual))
    end
end

function threaded_gradient!(f::F, Δx::AbstractArray, x::AbstractArray, ::ForwardDiff.Chunk{C}, check = Val{false}()) where {F,C}
    N = length(x)
    d = cld_fast(N, C)
    r = Ref{eltype(Δx)}()
    batch((d,min(d,Threads.nthreads())), Callable{F}(f), check, r, Δx, x) do (cf, check, r, Δx, x), start, stop
        evaluate_chunks!(cf.f, (r, Δx, x), start, stop, ForwardDiff.Chunk{C}(), check)
    end
    r[]
end

#### in-place jac, out-of-place f ####

function evaluate_jacobian_chunks!(f::F, (Δx,x), start, stop, ::ForwardDiff.Chunk{C}, check::Val{B}) where {F,C,B}
    Tag = tag(check, f, x)
    TagType = typeof(Tag)
    cfg = ForwardDiff.JacobianConfig(f, x, ForwardDiff.Chunk{C}(), Tag)
    # figure out loop bounds
    N = length(x)
    last_stop = cld_fast(N, C)
    is_last = last_stop == stop
    stop -= is_last

    # seed work arrays
    xdual = cfg.duals
    seed_zero_partials!(xdual, x)
    seeds = cfg.seeds

    # handle intermediate chunks
    for c ∈ start:stop
        # compute xdual
        i = (c-1) * C + 1
        ForwardDiff.seed!(xdual, x, i, seeds)

        # compute ydual
        ydual = f(xdual)

        # extract part of the Jacobian
        Δx_reshaped = ForwardDiff.reshape_jacobian(Δx, ydual, xdual)
        ForwardDiff.extract_jacobian_chunk!(TagType, Δx_reshaped, ydual, i, C)
        seed_zero_partials!(xdual, x, i)
    end

    # handle the last chunk
    if is_last
        lastchunksize = C + N - last_stop*C
        lastchunkindex = N - lastchunksize + 1

        # compute xdual
        ForwardDiff.seed!(xdual, x, lastchunkindex, seeds, lastchunksize)

        # compute ydual
        _ydual = f(xdual)

        # extract part of the Jacobian
        _Δx_reshaped = ForwardDiff.reshape_jacobian(Δx, _ydual, xdual)
        ForwardDiff.extract_jacobian_chunk!(TagType, _Δx_reshaped, _ydual, lastchunkindex, lastchunksize)
    end
end

function threaded_jacobian!(f::F, Δx::AbstractArray, x::AbstractArray, ::ForwardDiff.Chunk{C}, check = Val{false}()) where {F,C}
    N = length(x)
    d = cld_fast(N, C)
    batch((d,min(d,Threads.nthreads())), Callable{F}(f), check, Δx, x) do (cf, check, Δx, x), start, stop
        evaluate_jacobian_chunks!(cf.f, (Δx, x), start, stop, ForwardDiff.Chunk{C}(), check)
    end
    return Δx
end

# # #### in-place jac, in-place f ####

function evaluate_f_and_jacobian_chunks!(f!::F, (y,Δx,x), start, stop, ::ForwardDiff.Chunk{C}, check::Val{B}) where {F,C,B}
    Tag = tag(check, f!, x)
    TagType = typeof(Tag)
    cfg = ForwardDiff.JacobianConfig(f!, y, x, ForwardDiff.Chunk{C}(), Tag)

    # figure out loop bounds
    N = length(x)
    last_stop = cld_fast(N, C)
    is_last = last_stop == stop
    stop -= is_last

    # seed work arrays
    ydual, xdual = cfg.duals
    seed_zero_partials!(xdual, x)
    seeds = cfg.seeds
    Δx_reshaped = ForwardDiff.reshape_jacobian(Δx, ydual, xdual)

    # handle intermediate chunks
    for c ∈ start:stop
        # compute xdual
        i = (c-1) * C + 1
        ForwardDiff.seed!(xdual, x, i, seeds)

        # compute ydual
        f!(seed_zero_partials!(ydual, y), xdual)

        # extract part of the Jacobian
        ForwardDiff.extract_jacobian_chunk!(TagType, Δx_reshaped, ydual, i, C)
        seed_zero_partials!(xdual, x, i)
    end

    # handle the last chunk
    if is_last
        lastchunksize = C + N - last_stop*C
        lastchunkindex = N - lastchunksize + 1

        # compute xdual
        ForwardDiff.seed!(xdual, x, lastchunkindex, seeds, lastchunksize)

        # compute ydual
        f!(seed_zero_partials!(ydual, y), xdual)

        # extract part of the Jacobian
        ForwardDiff.extract_jacobian_chunk!(TagType, Δx_reshaped, ydual, lastchunkindex, lastchunksize)
        map!(ForwardDiff.value, y, ydual)
    end
end

function threaded_jacobian!(f!::F, y::AbstractArray, Δx::AbstractArray, x::AbstractArray, ::ForwardDiff.Chunk{C},check = Val{false}()) where {F,C}
    N = length(x)
    d = cld_fast(N, C)
    batch((d,min(d,Threads.nthreads())), Callable{F}(f!), check, y, Δx, x) do (cf, check, y, Δx, x), start, stop
        evaluate_f_and_jacobian_chunks!(cf.f, (y, Δx, x), start, stop, ForwardDiff.Chunk{C}(), check)
    end
    Δx
end

end
