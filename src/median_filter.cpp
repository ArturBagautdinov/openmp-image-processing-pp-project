#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <omp.h>

namespace {

using Pixel = std::uint8_t;
using Window = std::array<Pixel, 49>;
constexpr std::array<int, 3> windowSizes{3, 5, 7};
constexpr int endOfFile = std::char_traits<char>::eof();

struct Image {
    int width;
    int height;
    std::vector<Pixel> pixels;
};

bool isPgmWhitespace(int byte) {
    return byte == ' ' || byte == '\t' || byte == '\n' || byte == '\r' ||
           byte == '\v' || byte == '\f';
}

void skipPgmComment(std::istream& input) {
    for (int byte = input.peek(); byte != '\n' && byte != '\r' && byte != endOfFile;
         byte = input.peek()) {
        input.get();
    }
}

std::string readPgmToken(std::istream& input) {
    while (true) {
        const int byte = input.peek();
        if (isPgmWhitespace(byte)) {
            input.get();
        } else if (byte == '#') {
            skipPgmComment(input);
        } else {
            break;
        }
    }

    std::string token;
    for (int byte = input.peek();
         byte != endOfFile && byte != '#' && !isPgmWhitespace(byte);
         byte = input.peek()) {
        token.push_back(static_cast<char>(input.get()));
    }
    return token;
}

int parsePositiveInt(std::string_view value, const char* errorMessage) {
    int result = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result <= 0) {
        throw std::runtime_error(errorMessage);
    }
    return result;
}

Image readPgm(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open input file: " + path);
    }
    if (input.get() != 'P' || input.get() != '5' ||
        (!isPgmWhitespace(input.peek()) && input.peek() != '#')) {
        throw std::runtime_error("Expected a binary PGM (P5) file: " + path);
    }

    const int width = parsePositiveInt(readPgmToken(input), "Invalid PGM width.");
    const int height = parsePositiveInt(readPgmToken(input), "Invalid PGM height.");
    const int maxValue = parsePositiveInt(readPgmToken(input), "Invalid PGM maximum gray value.");
    if (maxValue != 255) {
        throw std::runtime_error("Expected PGM maximum gray value 255.");
    }

    if (input.peek() == '#') {
        skipPgmComment(input);
    }
    if (!isPgmWhitespace(input.get())) {
        throw std::runtime_error("Missing whitespace before PGM pixels: " + path);
    }

    const auto pixelCount = static_cast<std::uint64_t>(width) * height;
    if (pixelCount > std::vector<Pixel>().max_size() ||
        pixelCount > std::numeric_limits<std::streamsize>::max()) {
        throw std::runtime_error("PGM dimensions are too large: " + path);
    }

    const auto rasterStart = input.tellg();
    input.seekg(0, std::ios::end);
    const auto fileEnd = input.tellg();
    if (rasterStart == std::streampos(-1) || fileEnd == std::streampos(-1)) {
        throw std::runtime_error("Cannot determine input file size: " + path);
    }
    const auto bytesToRead = static_cast<std::streamsize>(pixelCount);
    if (fileEnd - rasterStart < bytesToRead) {
        throw std::runtime_error("PGM raster is incomplete: " + path);
    }

    input.seekg(rasterStart);
    Image image{width, height, std::vector<Pixel>(static_cast<std::size_t>(pixelCount))};
    if (!input.read(reinterpret_cast<char*>(image.pixels.data()), bytesToRead)) {
        throw std::runtime_error("Cannot read all PGM pixels: " + path);
    }
    return image;
}

void writePgm(const std::string& path, const Image& image) {
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot open output file: " + path);
    }
    output << "P5\n" << image.width << ' ' << image.height << "\n255\n";
    output.write(reinterpret_cast<const char*>(image.pixels.data()),
                 static_cast<std::streamsize>(image.pixels.size()));
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot save PGM file: " + path);
    }
}

int clampCoordinate(int coordinate, int offset, int length) {
    const auto shifted = static_cast<std::int64_t>(coordinate) + offset;
    return static_cast<int>(std::clamp<std::int64_t>(shifted, 0, length - 1));
}

void filterRow(const Image& input, Image& output, int row, int windowSize, Window& window) {
    const int radius = windowSize / 2;
    const int windowArea = windowSize * windowSize;
    const auto median = window.begin() + windowArea / 2;
    const auto windowEnd = window.begin() + windowArea;
    const auto width = static_cast<std::size_t>(input.width);
    const auto outputRow = static_cast<std::size_t>(row) * width;

    for (int column = 0; column < input.width; ++column) {
        auto next = window.begin();
        for (int dy = -radius; dy <= radius; ++dy) {
            const int sourceRow = clampCoordinate(row, dy, input.height);
            const auto rowStart = static_cast<std::size_t>(sourceRow) * width;
            for (int dx = -radius; dx <= radius; ++dx) {
                const int sourceColumn = clampCoordinate(column, dx, input.width);
                *next++ = input.pixels[rowStart + sourceColumn];
            }
        }
        std::nth_element(window.begin(), median, windowEnd);
        output.pixels[outputRow + column] = *median;
    }
}

void filterSequential(const Image& input, Image& output, int windowSize) {
    Window window;
    for (int row = 0; row < input.height; ++row) {
        filterRow(input, output, row, windowSize, window);
    }
}

int filterOpenMp(const Image& input, Image& output, int windowSize, int requestedThreads) {
    int actualThreads = 0;
    #pragma omp parallel default(none) shared(input, output, windowSize, actualThreads) num_threads(requestedThreads)
    {
        Window window;
        if (omp_get_thread_num() == 0) {
            actualThreads = omp_get_num_threads();
        }
        #pragma omp for schedule(static) nowait
        for (int row = 0; row < input.height; ++row) {
            filterRow(input, output, row, windowSize, window);
        }
    }
    return actualThreads;
}

Image makeOutput(const Image& input) {
    return {input.width, input.height, std::vector<Pixel>(input.pixels.size())};
}

void require(bool condition, const std::string& description) {
    if (!condition) {
        throw std::runtime_error("Self-test failed: " + description);
    }
}

Image sequentialTestResult(const Image& input, int windowSize) {
    auto output = makeOutput(input);
    filterSequential(input, output, windowSize);
    return output;
}

void runSelfTest() {
    const Image impulse{3, 3, {40, 40, 40, 40, 255, 40, 40, 40, 40}};
    require(sequentialTestResult(impulse, 3).pixels == std::vector<Pixel>(9, 40),
            "3x3 impulse removal");

    const Image gradient{3, 3, {10, 20, 30, 40, 50, 60, 70, 80, 90}};
    require(sequentialTestResult(gradient, 3).pixels.front() == 20,
            "top-left corner with clamp");

    const Image single{1, 1, {73}};
    const Image narrow{5, 1, {5, 30, 90, 40, 60}};
    require(sequentialTestResult(single, 7).pixels == single.pixels, "1x1 image");
    require(sequentialTestResult(narrow, 7).pixels == std::vector<Pixel>{5, 30, 40, 60, 60},
            "5x1 image with a 7x7 window");

    const Image pattern{7, 7, {
        200, 200, 200, 200, 200, 200, 200,
        200, 200,  90,  90,  90, 200, 200,
        200,  90,  10,  10,  10,  90, 200,
        200,  90,  10,  10,  10,  90, 200,
        200,  90,  10,  10,  10,  90, 200,
        200, 200,  90,  90,  90, 200, 200,
        200, 200, 200, 200, 200, 200, 200
    }};
    constexpr std::array<Pixel, 3> expectedCenter{10, 90, 200};
    for (std::size_t i = 0; i < windowSizes.size(); ++i) {
        const int windowSize = windowSizes[i];
        const auto sequential = sequentialTestResult(pattern, windowSize);
        const std::string window = "window " + std::to_string(windowSize);
        require(sequential.pixels[3 * 7 + 3] == expectedCenter[i], window + ": wrong center pixel");
        for (const int threads : {1, 4}) {
            auto parallel = makeOutput(pattern);
            const int actual = filterOpenMp(pattern, parallel, windowSize, threads);
            const std::string test = window + ", requested threads " + std::to_string(threads);
            require(threads == 1 ? actual == 1 : actual > 1, test + ": wrong OpenMP team size");
            require(parallel.pixels == sequential.pixels, test + ": pixel mismatch");
        }
    }
    std::cout << "Self-test passed.\n";
}

void printUsage(std::ostream& output) {
    output << "Usage:\n"
           << "  ./median_filter input.pgm output.pgm seq <3|5|7>\n"
           << "  ./median_filter input.pgm output.pgm omp <3|5|7> <threads>\n"
           << "  ./median_filter --self-test\n"
           << "  ./median_filter --help\n"
           << "Input: binary grayscale PGM (P5), maximum gray value 255.\n";
}

int run(int argc, char* argv[]) {
    const std::string_view option = argc == 2 ? argv[1] : "";
    if (option == "--help") {
        printUsage(std::cout);
        return 0;
    }
    if (option == "--self-test") {
        omp_set_dynamic(0);
        runSelfTest();
        return 0;
    }
    const std::string_view mode = argc >= 4 ? argv[3] : "";
    const bool useOpenMp = mode == "omp";
    if (argc != (useOpenMp ? 6 : 5)) {
        printUsage(std::cerr);
        throw std::runtime_error("Invalid number of arguments.");
    }
    if (mode != "seq" && !useOpenMp) {
        throw std::runtime_error("Mode must be seq or omp.");
    }
    const int windowSize = parsePositiveInt(argv[4], "Window size must be 3, 5 or 7.");
    if (std::find(windowSizes.begin(), windowSizes.end(), windowSize) == windowSizes.end()) {
        throw std::runtime_error("Window size must be 3, 5 or 7.");
    }

    int requestedThreads = 1;
    if (useOpenMp) {
        requestedThreads = parsePositiveInt(argv[5], "Thread count must be a positive integer.");
        omp_set_dynamic(0);
    }
    const auto input = readPgm(argv[1]);
    auto output = makeOutput(input);

    int actualThreads = 1;
    const double start = omp_get_wtime();
    if (useOpenMp) {
        actualThreads = filterOpenMp(input, output, windowSize, requestedThreads);
    } else {
        filterSequential(input, output, windowSize);
    }
    const double elapsedMs = (omp_get_wtime() - start) * 1000.0;

    writePgm(argv[2], output);
    std::cout << "Image: " << input.width << " x " << input.height << '\n'
              << "Window: " << windowSize << " x " << windowSize << '\n'
              << "Mode: " << mode << '\n';
    if (useOpenMp) {
        std::cout << "Threads requested: " << requestedThreads << '\n'
                  << "Threads actual: " << actualThreads << '\n';
    }
    std::cout << "Filter time: " << std::fixed << std::setprecision(6) << elapsedMs << " ms\n"
              << "Saved: " << argv[2] << '\n';
    return 0;
}

}

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
