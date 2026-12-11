# nn: nearest neighbours of a (lat, lng) point among hurricane records (Rodinia).
# Ported from nn-cuda. Usage: julia --project=../jacc-common main.jl <filelist> -r <n> -lat <f> -lng <f> -i <repeat> [-q] [-t]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

struct LatLong
    lat::Float32
    lng::Float32
end

mutable struct Record
    recString::String
    distance::Float32
end

@inline function nn_kernel(i, lat::Float32, lng::Float32, locations, distances)
    @inbounds latLong = locations[i]
    dlat = lat - latLong.lat
    dlng = lng - latLong.lng
    # muladd: nvcc contracts the sum of products into an fma
    @inbounds distances[i] = sqrt(muladd(dlat, dlat, dlng * dlng))
    return nothing
end

function FindNearestNeighbors(numRecords, locations, lat, lng, distances, repeat)
    d_locations = JACC.array(locations)
    d_distances = JACC.array(Float32, numRecords)

    time = elapsed_ns() do
        for i in 1:repeat
            JACC.parallel_for(range = numRecords, f = nn_kernel, args = (lat, lng, d_locations, d_distances),
                threads = 64, sync = false, shmem_size = 0)
        end
    end
    @printf("Average kernel execution time: %f (us)\n", (time * Float64(1.0f-3)) / repeat)

    copyto!(distances, 1, d_distances, 1, numRecords)
    finalize(d_locations)
    finalize(d_distances)
end

c_atof(s) = parse(Float64, strip(s))

function loadData(filename, records, locations)
    recNum = 0
    for dbname in split(read(filename, String))
        if !isfile(dbname)
            println("error opening a db")
            exit(1)
        end
        for line in eachline(dbname)
            rec = line[1:min(48, end)]  # fgets(recString, 49, fp)
            # parse for lat and long
            push!(locations, LatLong(Float32(c_atof(rec[29:33])), Float32(c_atof(rec[34:38]))))
            push!(records, Record(rec, 0.0f0))
            recNum += 1
        end
    end
    return recNum
end

function findLowest(records, distances, numRecords, topN)
    for i in 1:topN
        minLoc = i
        for j in i:numRecords
            val = distances[j]
            if val < distances[minLoc]
                minLoc = j
            end
        end
        # the original's "swap" copies records[minLoc] into records[i] and back
        # through a pointer to records[i], so records[minLoc] keeps its value
        records[i] = Record(records[minLoc].recString, records[minLoc].distance)

        distances[i], distances[minLoc] = distances[minLoc], distances[i]

        # add distance to the min we just found
        records[i].distance = distances[i]
    end
end

function printUsage()
    print("""Nearest Neighbor Usage

nearestNeighbor [filename] -r [int] -lat [float] -lng [float] [-hqt] 

example:
\$ ./nearestNeighbor filelist.txt -r 5 -lat 30 -lng 90 -i 100

filename     the filename that lists the data input files
-r [int]     the number of records to return (default: 10)
-i [int]     kernel execution count (default: 1)
-lat [float] the latitude for nearest neighbors (default: 0)
-lng [float] the longitude for nearest neighbors (default: 0)

-h, --help   Display the help file
-q           Quiet mode. Suppress all text output.
-t           Print timing information.


Notes: 1. The filename is required as the first parameter.
""")
end

function main(args)
    resultsCount, quiet, timing, repeat = 10, false, false, 1
    lat, lng = 0.0f0, 0.0f0

    # parseCommandline
    if length(args) < 1
        printUsage()
        return 0
    end
    filename = args[1]
    i = 1
    while i <= length(args)
        a = args[i]
        if startswith(a, "-") && length(a) >= 2
            flag = a[2]
            if flag == 'r'
                i += 1; resultsCount = parse(Int, args[i])
            elseif flag == 'l'
                if length(a) >= 3 && a[3] == 'a'
                    lat = Float32(parse(Float64, args[i+1]))
                else
                    lng = Float32(parse(Float64, args[i+1]))
                end
                i += 1
            elseif flag == 'i'
                repeat = parse(Int, args[i+1]); i += 1
            elseif flag == 'h'
                printUsage()
                return 0
            elseif flag == 'q'
                quiet = true
            elseif flag == 't'
                timing = true
            end
        end
        i += 1
    end

    records = Record[]
    locations = LatLong[]
    numRecords = loadData(filename, records, locations)

    if !quiet
        @printf("Number of records: %d\n", numRecords)
        @printf("Finding the %d closest neighbors.\n", resultsCount)
    end

    if resultsCount > numRecords
        resultsCount = numRecords
    end

    # JIT warm-up (untimed): one launch on a single record
    let d_loc = JACC.array(locations[1:1]), d_dist = JACC.array(Float32, 1)
        JACC.parallel_for(range = 1, f = nn_kernel, args = (lat, lng, d_loc, d_dist), threads = 64, shmem_size = 0)
        @sprintf("%f", 1.0)
    end

    start = time_ns()
    recordDistances = Vector{Float32}(undef, numRecords)
    FindNearestNeighbors(numRecords, locations, lat, lng, recordDistances, repeat)
    t = time_ns() - start
    if timing
        @printf("Device offloading time %f (s)\n", t * 1e-9)
    end

    # find the resultsCount least distances
    findLowest(records, recordDistances, numRecords, resultsCount)

    # print out results
    if !quiet
        for i in 1:resultsCount
            @printf("%s --> Distance=%f\n", records[i].recString, records[i].distance)
        end
    end
    return 0
end

exit(main(ARGS))
