# wordcount: count word starts (alphabetical character after a non-alphabetical
# one). Ported from wordcount-cuda (wc.cu + ../wordcount-sycl/main.cpp); the
# thrust::inner_product over two shifted sequences becomes `mapreduce` over two
# shifted views of the device array (GPUArrays' generic reduction kernel).
# Usage: main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# C char is signed; every input byte here is ASCII, so UInt8 compares the same
@inline is_alpha(c::UInt8) = c >= UInt8('A') && c <= UInt8('z')
@inline is_word_start(left::UInt8, right::UInt8) = Int32(is_alpha(right) && !is_alpha(left))

function word_count(input::Vector{UInt8})
    isempty(input) && return 0
    n = length(input)
    d_input = JACC.array(input)  # transfer to device (thrust::device_vector)
    wc = n > 1 ? mapreduce(is_word_start, +, view(d_input, 1:(n - 1)), view(d_input, 2:n);
                           init = Int32(0)) : Int32(0)
    front = Vector{UInt8}(undef, 1)
    copyto!(front, 1, d_input, 1, 1)  # d_input.front()
    if is_alpha(front[1])
        wc += Int32(1)
    end
    finalize(d_input)
    return Int(wc)
end

function word_count_reference(input::Vector{UInt8})
    isempty(input) && return 0
    wc = Int32(0)
    @inbounds for i in 1:(length(input) - 1)
        wc += is_word_start(input[i], input[i + 1])
    end
    if is_alpha(input[1])
        wc += Int32(1)
    end
    return Int(wc)
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    # Paragraph from 'The Raven' by Edgar Allan Poe
    raw_input = "  But the raven, sitting lonely on the placid bust, spoke only,\n" *
                "  That one word, as if his soul in that one word he did outpour.\n" *
                "  Nothing further then he uttered - not a feather then he fluttered -\n" *
                "  Till I scarcely more than muttered `Other friends have flown before -\n" *
                "  On the morrow he will leave me, as my hopes have flown before.'\n" *
                "  Then the bird said, `Nevermore.'\n"

    println("Text sample:")
    println(raw_input)

    input = [codeunits(raw_input); 0x00]  # sizeof(raw_input) includes the NUL

    wc = word_count_reference(input)
    println("Host: Text sample contains ", wc, " words")
    wc = word_count(input)
    println("Device: Text sample contains ", wc, " words")

    println("Test word count with random inputs")
    g = CRand(123)
    ok = true
    tab = codeunits("abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    sz = length(tab)

    i = 1
    while i <= 100_000_000
        random_input = Vector{UInt8}(undef, i)
        for c in 1:i
            random_input[c] = tab[crand(g) % sz + 1]
        end
        if word_count_reference(random_input) != word_count(random_input)
            ok = false
            break
        end
        i *= 10
    end
    println(ok ? "PASS" : "FAIL")

    len = 1024 * 1024 * 256
    random_input = Vector{UInt8}(undef, len)
    for c in 1:len
        random_input[c] = tab[crand(g) % sz + 1]
    end

    println("Performance evaluation for random texts of character length ", len)
    GC.gc()
    timed() = for _ in 1:repeat
        word_count(random_input)
    end
    t = elapsed_ns(timed)
    @printf("Average time of word count: %g (s)\n", t * 1.0f-9 / repeat)
end

main(ARGS)
