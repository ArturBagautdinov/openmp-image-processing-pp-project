TARGET = gaussian_filter
ifeq ($(OS),Windows_NT)
CXX = g++
TARGET = gaussian_filter.exe
else ifeq ($(shell uname -s),Darwin)
CXX = g++-15
MACOS_SDK := $(shell xcrun --sdk macosx --show-sdk-path)
SDK_FLAGS = -isysroot "$(MACOS_SDK)"
else
CXX = g++
endif
CXXFLAGS ?= -O2 -Wall -Wextra
OPENMP_FLAGS ?= -fopenmp

.PHONY: all test clean
all: $(TARGET)

$(TARGET): gaussian_filter.cpp Makefile
	$(CXX) $(SDK_FLAGS) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $(OPENMP_FLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

test: $(TARGET)
	./$(TARGET) --self-test

clean:
	$(RM) $(TARGET)
