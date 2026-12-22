CC ?= gcc
MPICC ?= mpicc
MPIEXEC ?= mpirun
PYTHON ?= python3
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
DEPS_ROOT ?= $(wildcard build/deps/root)
ORT_HOME ?= $(firstword $(wildcard build/onnxruntime-linux-*/))

ifneq ($(DEPS_ROOT),)
MULTIARCH := $(shell $(CC) -print-multiarch)
DATASET_CPPFLAGS := -I$(DEPS_ROOT)/usr/include -I$(DEPS_ROOT)/usr/include/$(MULTIARCH)
DATASET_LIBS := $(addprefix $(DEPS_ROOT)/usr/lib/$(MULTIARCH)/,libjansson.a libjpeg.a)
else
DATASET_LIBS := -ljansson -ljpeg
endif

.PHONY: all smoke test integration

ENGINE_SOURCES := backend/main.c backend/parallel_search.c backend/search_engine.c backend/index_manager.c backend/index_pipeline.c backend/feature_extractor.c backend/dataset_manager.c backend/image_decoder.c
ENGINE_HEADERS := $(wildcard backend/*.h)

all: build/visionx build/visionx-dataset

build:
	mkdir -p $@

build/visionx-dataset: backend/dataset_cli.c backend/dataset_manager.c backend/dataset_manager.h backend/image_decoder.c backend/image_decoder.h | build
	$(CC) $(CPPFLAGS) $(DATASET_CPPFLAGS) $(CFLAGS) -fopenmp $(LDFLAGS) backend/dataset_cli.c backend/dataset_manager.c backend/image_decoder.c -o $@ $(DATASET_LIBS) $(LDLIBS)

build/visionx: $(ENGINE_SOURCES) $(ENGINE_HEADERS) | build
	@test -n "$(ORT_HOME)" && test -f "$(ORT_HOME)/include/onnxruntime_c_api.h" || { echo "Set ORT_HOME to the extracted ONNX Runtime C SDK." >&2; exit 1; }
	$(MPICC) $(CPPFLAGS) $(DATASET_CPPFLAGS) -I"$(ORT_HOME)/include" $(CFLAGS) -fopenmp -pthread $(LDFLAGS) $(ENGINE_SOURCES) -o $@ $(DATASET_LIBS) -L"$(ORT_HOME)/lib" -Wl,-rpath,"$(abspath $(ORT_HOME)/lib)" -lonnxruntime -lm $(LDLIBS)

build/pdc-smoke: tests/pdc_smoke.c | build
	$(MPICC) $(CPPFLAGS) $(CFLAGS) -fopenmp $(LDFLAGS) $< -o $@ $(LDLIBS)

smoke: build/pdc-smoke
	OMP_DYNAMIC=FALSE OMP_NUM_THREADS=2 $(MPIEXEC) -np 2 ./build/pdc-smoke

test: build/visionx-dataset
	$(PYTHON) tests/test_dataset.py ./build/visionx-dataset

integration: build/visionx
	$(PYTHON) -m unittest discover -s tests -p test_integration.py
