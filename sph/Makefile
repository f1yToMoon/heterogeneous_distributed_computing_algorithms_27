CXXFLAGS += -ffp-contract=off
program := sph
sources := main.cc ../common/theora.cc
LDLIBS := -lglut -lGLEW -lGLU -lGL -ltheoraenc -ltheoradec -logg -lpng
include ../common/build.mk

.PHONY: run vglrun
run: build/sph
	PATH="$(abspath ../.local/usr/bin):$$PATH" xvfb-run -a ./build/sph
vglrun: build/sph
	env LD_LIBRARY_PATH=$(LIBRARY_PATH) vglrun ./build/sph
