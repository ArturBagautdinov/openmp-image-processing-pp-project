#include <omp.h>

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using Pixels = std::vector<std::uint8_t>;

struct Image {
    int width;
    int height;
    Pixels pixels;
    int channels = 1;
};

int positive_int(const std::string& value, const std::string& name) {
    int n = 0;
    const char* end = value.data() + value.size();
    auto result = std::from_chars(value.data(), end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < 1)
        throw std::runtime_error(name + ": требуется положительное целое число");
    return n;
}

std::string header_token(std::istream& in) {
    while (in >> std::ws && in.peek() == '#')
        in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    std::string token;
    for (int c = in.peek(); c != EOF && c != '#' && !std::isspace(c); c = in.peek())
        token.push_back(static_cast<char>(in.get()));
    if (token.empty()) throw std::runtime_error("Неполный заголовок изображения");
    return token;
}

Image read_image(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Не удалось открыть " + path);
    const std::string format = header_token(in);
    if (format != "P5" && format != "P6") throw std::runtime_error("Требуется PGM P5 или PPM P6");
    const int channels = format == "P6" ? 3 : 1;
    const int w = positive_int(header_token(in), "Ширина");
    const int h = positive_int(header_token(in), "Высота");
    if (header_token(in) != "255") throw std::runtime_error("Требуется maxval 255");

    if (in.peek() == '#') in.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
    else {
        const int separator = in.get();
        if (separator == EOF || !std::isspace(separator))
            throw std::runtime_error("Пропущен разделитель перед пикселями");
        if (separator == '\r' && in.peek() == '\n') in.get();
    }
    const auto count = static_cast<std::uint64_t>(w) * h * channels;
    const auto start = in.tellg();
    in.seekg(0, std::ios::end);
    const auto available = in.tellg() - start;
    if (!in || available < 0 || count > static_cast<std::uint64_t>(available))
        throw std::runtime_error("Недостаточно данных пикселей в " + path);
    if (count > Pixels().max_size()) throw std::runtime_error("Изображение слишком велико");
    in.seekg(start);
    Image image{w, h, Pixels(static_cast<std::size_t>(count)), channels};
    if (!in.read(reinterpret_cast<char*>(image.pixels.data()), count))
        throw std::runtime_error("Ошибка чтения " + path);
    return image;
}

void write_image(const std::string& path, const Image& image) {
    std::ofstream out(path, std::ios::binary);
    out << (image.channels == 3 ? "P6\n" : "P5\n") << image.width << ' ' << image.height << "\n255\n";
    out.write(reinterpret_cast<const char*>(image.pixels.data()), image.pixels.size());
    out.close();
    if (!out) throw std::runtime_error("Не удалось записать " + path);
}

struct Kernel {
    std::vector<int> weights;
    int divisor;  // Сумма всех весов двумерного ядра.
};

Kernel make_kernel(int size) {
    switch (size) {
        case 3: return {{1, 2, 1}, 16};
        case 5: return {{1, 4, 6, 4, 1}, 256};
        case 7: return {{1, 6, 15, 20, 15, 6, 1}, 4096};
        default: throw std::runtime_error("Размер окна должен быть 3, 5 или 7");
    }
}

template<int Channels>
void blur_channels(const Image& src, Pixels& dst, int y, const Kernel& kernel) {
    const int size = static_cast<int>(kernel.weights.size());
    const int radius = size / 2;
    const std::size_t width = src.width;
    for (int x = 0; x < src.width; ++x) {
        int sums[Channels]{};
        for (int i = 0; i < size; ++i) {
            const auto row = std::clamp<std::int64_t>(std::int64_t(y) + i - radius, 0, src.height - 1);
            for (int j = 0; j < size; ++j) {
                const auto col = std::clamp<std::int64_t>(std::int64_t(x) + j - radius, 0, src.width - 1);
                const int weight = kernel.weights[i] * kernel.weights[j];
                const auto offset = (row * width + col) * Channels;
                for (int c = 0; c < Channels; ++c)
                    sums[c] += weight * src.pixels[offset + c];
            }
        }
        const auto offset = (y * width + x) * Channels;
        for (int c = 0; c < Channels; ++c)
            dst[offset + c] = static_cast<std::uint8_t>((sums[c] + kernel.divisor / 2) / kernel.divisor);
    }
}

void blur_row(const Image& src, Pixels& dst, int y, const Kernel& kernel) {
    if (src.channels == 3) blur_channels<3>(src, dst, y, kernel);
    else blur_channels<1>(src, dst, y, kernel);
}

void gaussian_seq(const Image& src, Pixels& dst, const Kernel& kernel) {
    for (int y = 0; y < src.height; ++y) blur_row(src, dst, y, kernel);
}

int gaussian_omp(const Image& src, Pixels& dst, const Kernel& kernel, int threads) {
    int actual_threads = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp master
        actual_threads = omp_get_num_threads();

        #pragma omp for schedule(static)
        for (int y = 0; y < src.height; ++y) blur_row(src, dst, y, kernel);
    }
    return actual_threads;
}

void check_case(const std::string& name, const Image& src, const Pixels& expected, int size = 3) {
    const Kernel kernel = make_kernel(size);
    Pixels seq(src.pixels.size());
    gaussian_seq(src, seq, kernel);
    if (seq != expected) throw std::runtime_error("Тест seq: " + name);
    for (int threads : {1, 2, 4}) {
        Pixels par(src.pixels.size());
        const int actual = gaussian_omp(src, par, kernel, threads);
        if (actual != threads) {
            throw std::runtime_error("Тест OpenMP: запрошено потоков: " + std::to_string(threads)
                                     + ", фактически: " + std::to_string(actual));
        }
        if (par != seq) throw std::runtime_error("Тест omp: " + name);
    }
}

void self_test() {
    omp_set_dynamic(0);
    for (int size : {3, 5, 7}) {
        check_case("1x1", {1, 1, {73}}, {73}, size);
        check_case("постоянное поле", {4, 3, Pixels(12, 255)}, Pixels(12, 255), size);
    }
    const Image rgb{2, 1, {0, 64, 255, 128, 64, 0}, 3};
    check_case("RGB 3x3", rgb, {32, 64, 191, 96, 64, 64}, 3);
    check_case("RGB 5x5", rgb, {40, 64, 175, 88, 64, 80}, 5);
    check_case("RGB 7x7", rgb, {44, 64, 167, 84, 64, 88}, 7);
    const Image line{7, 1, {0, 0, 0, 128, 0, 0, 0}};
    check_case("импульс 5x5", line, {0, 8, 32, 48, 32, 8, 0}, 5);
    check_case("импульс 7x7", line, {2, 12, 30, 40, 30, 12, 2}, 7);
    check_case("края строки", {3, 1, {0, 64, 128}}, {16, 64, 112});
    check_case("левый верхний угол", {2, 2, {255, 0, 0, 0}}, {143, 48, 48, 16});
    Image impulse{5, 5, Pixels(25, 0)};
    impulse.pixels[12] = 255;
    check_case("белая точка на чёрном фоне", impulse, {
        0,  0,  0,  0, 0,
        0, 16, 32, 16, 0,
        0, 32, 64, 32, 0,
        0, 16, 32, 16, 0,
        0,  0,  0,  0, 0
    });
    std::cout << "Все проверки пройдены (seq и OpenMP).\n";
}

void usage(std::ostream& out) {
    out << "Размытие Гаусса, K = 3, 5 или 7 (по умолчанию 3), PGM P5 или PPM P6 (maxval 255)\n"
        << "  ./gaussian_filter input.pgm output.pgm seq [K]\n"
        << "  ./gaussian_filter input.pgm output.pgm omp [K] THREADS\n"
        << "  ./gaussian_filter photo.ppm blurred.ppm omp 7 4\n"
        << "  ./gaussian_filter --self-test\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") { usage(std::cout); return 0; }
        if (argc == 2 && std::string(argv[1]) == "--self-test") { self_test(); return 0; }
        const std::string mode = argc > 3 ? argv[3] : "";
        const int base_argc = mode == "omp" ? 5 : 4;
        if ((mode != "seq" && mode != "omp") || (argc != base_argc && argc != base_argc + 1)) {
            usage(std::cerr);
            return 1;
        }
        const int size = argc == base_argc ? 3 : positive_int(argv[4], "Размер окна");
        const Kernel kernel = make_kernel(size);
        const int requested = mode == "omp" ? positive_int(argv[argc - 1], "Число потоков") : 1;
        const Image src = read_image(argv[1]);
        Image dst{src.width, src.height, Pixels(src.pixels.size()), src.channels};

        int actual = 1;
        const double start = omp_get_wtime();
        if (mode == "seq") gaussian_seq(src, dst.pixels, kernel);
        else actual = gaussian_omp(src, dst.pixels, kernel, requested);
        const double ms = (omp_get_wtime() - start) * 1000.0;

        write_image(argv[2], dst);
        std::cout << "size=" << src.width << 'x' << src.height << " kernel=" << size << 'x' << size << " mode=" << mode
                  << " requested_threads=" << requested << " actual_threads=" << actual
                  << " time_ms=" << std::fixed << std::setprecision(6) << ms
                  << " output=" << argv[2] << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Ошибка: " << e.what() << '\n';
        return 1;
    }
}
