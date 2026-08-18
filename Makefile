CXX := g++
CXXFLAGS := -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Iinclude
LDFLAGS := -fopenmp

SRCS := src/tensor.cpp \
        src/lateral_coupling.cpp \
        src/fe_dynamics.cpp \
        src/fe_layer.cpp \
        src/layers.cpp \
        src/fe_transformer.cpp \
        src/tokenizer.cpp \
        src/dataset.cpp

OBJS := $(SRCS:.cpp=.o)

.PHONY: all clean test

all: build/fet build/test_fet

build/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/fet: $(patsubst src/%.cpp,build/%.o,$(SRCS)) build/main.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/test_fet: $(patsubst src/%.cpp,build/%.o,$(SRCS)) build/tests_test_fet.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

build/tests_test_fet.o: tests/test_fet.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

test: build/test_fet
	./build/test_fet

clean:
	rm -rf build

