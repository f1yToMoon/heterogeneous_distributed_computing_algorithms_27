CXXFLAGS += -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra
CPPFLAGS += -I../common
LDLIBS += -lOpenCL
# Optional development packages unpacked locally, without system installation.
ifneq ($(wildcard ../.local/usr/include/CL),)
local_lib := ../.local/usr/lib/$(shell $(CXX) -dumpmachine)
CPPFLAGS += -isystem ../.local/usr/include
LDFLAGS += -L$(local_lib) -Wl,-rpath,'$$ORIGIN/../../$(patsubst ../%,%,$(local_lib))'
endif

build/$(program): $(sources) $(wildcard *.hh ../common/*.hh) Makefile ../common/build.mk
	@mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(sources) $(LDFLAGS) $(LDLIBS) -o $@

.PHONY: clean
clean:
	rm -rf build
