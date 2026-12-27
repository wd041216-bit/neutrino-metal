XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
AR := $(XCRUN) -sdk macosx ar
BUILD_ID_PYTHON ?= python3

BUILD := build
TARGET := $(BUILD)/neutrino
METAL_BUILD := $(BUILD)/metal
ENGINE_BUILD := $(BUILD)/engine
ENGINE_LIBRARY := $(ENGINE_BUILD)/libneutrino.a
T := $(BUILD)/engine-tests

MACOS_MIN_VERSION := 26.4
MACOS_TARGET_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
PROD_METALFLAGS := -std=metal4.0 -O3 -Wall -Wextra -Werror -Iruntime $(MACOS_TARGET_FLAG)
ENGINE_CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -Iruntime $(MACOS_TARGET_FLAG)
ENGINE_OBJCXXFLAGS := $(ENGINE_CXXFLAGS) -fobjc-arc
ENGINE_TEST_CXXFLAGS := $(ENGINE_OBJCXXFLAGS) -Idev
ENGINE_DEPFLAGS := -MMD -MP
ENGINE_LINKFLAGS := -framework Foundation -framework Metal -framework IOKit \
	-framework IOSurface -framework AVFoundation -framework CoreMedia \
	-framework CoreVideo

PRODUCTION_KERNEL_SOURCES := $(sort $(wildcard \
	runtime/metal/kernels/prefill/*.metal \
	runtime/metal/kernels/decode/*.metal \
	runtime/metal/kernels/shared/*.metal))
PRODUCTION_KERNEL_NAMES := $(patsubst runtime/metal/kernels/%.metal,%,$(PRODUCTION_KERNEL_SOURCES))
PRODUCTION_AIRS := $(addprefix $(METAL_BUILD)/,$(addsuffix .air,$(PRODUCTION_KERNEL_NAMES)))
KERNEL_HEADERS := $(sort $(wildcard runtime/metal/abi/*.h runtime/metal/kernels/common/*.h))

LIB := $(BUILD)/neutrino.metallib
HOST_STEP_SOURCE := runtime/metal/kernels/host_step.metal
HOST_STEP_LIB := $(BUILD)/host-step.metallib

BUILD_CONFIG_TOOL := dev/tools/build_config.py
BUILD_ID_SCRIPT := dev/tools/build_identity.py
BUILD_ID_HEADER := $(ENGINE_BUILD)/BuildIdentity.hpp
BUILD_ID_STAMP := $(ENGINE_BUILD)/build-identity.json
BUILD_ID_CONSTANT_ARGS = \
	--constant 'engine_cxxflags=$(ENGINE_CXXFLAGS)' \
	--constant 'engine_objcxxflags=$(ENGINE_OBJCXXFLAGS)' \
	--constant 'engine_linkflags=$(ENGINE_LINKFLAGS)' \
	--constant 'production_metalflags=$(PROD_METALFLAGS)'
BUILD_ID_ARGS = --header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) $(BUILD_ID_CONSTANT_ARGS)

shell-quote = '$(subst ','"'"',$(1))'
digest = $(shell printf %s $(call shell-quote,$(1)) | shasum -a 256 | cut -c1-16)
BUILD_RULES := $(shell shasum -a 256 Makefile $(BUILD_CONFIG_TOOL))
CONFIG_DIGEST := $(call digest,$(BUILD_RULES)|$(CXX)|$(ENGINE_CXXFLAGS)|$(ENGINE_OBJCXXFLAGS)|$(ENGINE_DEPFLAGS)|$(ENGINE_LINKFLAGS)|$(AR))
METAL_CONFIG_DIGEST := $(call digest,$(BUILD_RULES)|$(METAL)|$(PROD_METALFLAGS)|$(METALLIB))
TEST_CONFIG_DIGEST := $(call digest,$(CONFIG_DIGEST)|$(ENGINE_TEST_CXXFLAGS))
RUN_CONFIGURED = $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) record \
	--output $(call shell-quote,$@) --config $(patsubst %=$@,%,$(filter %=$@,$(CONFIGURED))) --
BUILD_INPUTS = $(filter-out force-build-config,$^)

ENGINE_CPP_SOURCES := $(sort $(wildcard runtime/ops/*.cpp runtime/metal/*.cpp runtime/engine/*.cpp runtime/model/*.cpp))
ENGINE_MM_SOURCES := $(sort $(wildcard runtime/ane/*.mm runtime/metal/*.mm runtime/engine/*.mm runtime/model/*.mm runtime/VideoFrames.mm))
ENGINE_OBJECTS := \
	$(patsubst runtime/%.cpp,$(ENGINE_BUILD)/%.o,$(ENGINE_CPP_SOURCES)) \
	$(patsubst runtime/%.mm,$(ENGINE_BUILD)/%.o,$(ENGINE_MM_SOURCES))

ENGINE_MAIN_OBJECT := $(ENGINE_BUILD)/main.o
ENGINE_INSTRUMENTED_METAL_OBJECT := $(ENGINE_BUILD)/metal/MetalBackendInstrumented.o
ENGINE_INSTRUMENTED_ANE_OBJECT := $(ENGINE_BUILD)/ane/ProgramInstrumented.o
ENGINE_INSTRUMENTED_RUNTIME_OBJECT := $(ENGINE_BUILD)/model/RuntimeInstrumented.o

PRODUCTION_CONFIG_TARGETS := $(ENGINE_OBJECTS) $(ENGINE_MAIN_OBJECT) \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(ENGINE_LIBRARY) $(TARGET)

TEST_BINS := $(T)/fv51 $(T)/relative-attention $(T)/inkling-vision-metal
BENCH_BINS := $(T)/decode-profile $(T)/neutrino-greedy
TEST_CONFIG_TARGETS := $(TEST_BINS) $(BENCH_BINS)

.PHONY: all tests bench clean force-build-identity force-build-config

all: $(TARGET) $(LIB) $(HOST_STEP_LIB)
tests: $(TEST_BINS) $(LIB) $(HOST_STEP_LIB)
bench: $(BENCH_BINS) $(LIB) $(HOST_STEP_LIB)

-include $(patsubst %.o,%.d,$(filter %.o,$(PRODUCTION_CONFIG_TARGETS)))

force-build-identity:

$(BUILD_ID_STAMP): force-build-identity
	@$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) write $(BUILD_ID_ARGS) >/dev/null

$(BUILD_ID_HEADER): $(BUILD_ID_STAMP)
	@:

$(METAL_BUILD)/%.air: runtime/metal/kernels/%.metal $(KERNEL_HEADERS)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

$(LIB): $(PRODUCTION_AIRS)
	$(RM) $@
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(HOST_STEP_LIB): $(HOST_STEP_SOURCE)
	$(RM) $@
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) $< -o $@ || { rm -f $@; \
		echo "warning: Metal did not build $@; awake host steps will run as plain ones" >&2; }

$(ENGINE_BUILD)/%.o: runtime/%.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_BUILD)/%.o: runtime/%.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_INSTRUMENTED_METAL_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_BACKEND_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_ANE_OBJECT): runtime/ane/Program.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_ANE_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT): runtime/model/Runtime.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DSPLASH_RUNTIME_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_MAIN_OBJECT): runtime/main.mm $(BUILD_ID_HEADER)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-include $(BUILD_ID_HEADER) -c $< -o $@

$(ENGINE_LIBRARY): $(ENGINE_OBJECTS)
	$(RM) $@
	$(RUN_CONFIGURED) $(AR) rcs $@ $(BUILD_INPUTS)

$(TARGET): $(ENGINE_MAIN_OBJECT) $(ENGINE_LIBRARY) $(LIB) | $(HOST_STEP_LIB)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_MAIN_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_LINKFLAGS) -o $@

NATIVE_HEADERS := $(shell find runtime dev -name '*.h' -o -name '*.hpp')

$(TEST_CONFIG_TARGETS): $(ENGINE_LIBRARY) $(NATIVE_HEADERS)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) \
		$(filter-out %.h %.hpp %.a %.metallib,$(BUILD_INPUTS)) $(ENGINE_LIBRARY) $(ENGINE_LINKFLAGS) -o $@

$(T)/fv51: dev/tests/engine/fv51_test.cpp $(LIB)
$(T)/relative-attention: dev/tests/engine/relative_attention_metal_test.mm $(LIB)
$(T)/inkling-vision-metal: dev/tests/engine/inkling_vision_metal_test.mm $(LIB)
$(T)/decode-profile: dev/benchmarks/decode_profile.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)
$(T)/neutrino-greedy: dev/benchmarks/neutrino_greedy.mm $(ENGINE_INSTRUMENTED_METAL_OBJECT) \
	$(ENGINE_INSTRUMENTED_RUNTIME_OBJECT) $(LIB)

clean:
	rm -rf $(BUILD)

PRODUCTION_AIR_CONFIG := $(call digest,$(METAL_CONFIG_DIGEST)|$(KERNEL_HEADERS))
PRODUCTION_LIB_CONFIG := $(call digest,$(PRODUCTION_AIR_CONFIG)|$(PRODUCTION_KERNEL_SOURCES))
CONFIGURED := $(addprefix $(CONFIG_DIGEST)=,$(PRODUCTION_CONFIG_TARGETS)) \
	$(addprefix $(METAL_CONFIG_DIGEST)=,$(HOST_STEP_LIB)) \
	$(addprefix $(PRODUCTION_AIR_CONFIG)=,$(PRODUCTION_AIRS)) \
	$(addprefix $(PRODUCTION_LIB_CONFIG)=,$(LIB)) \
	$(addprefix $(TEST_CONFIG_DIGEST)=,$(TEST_CONFIG_TARGETS))
STALE_CONFIG_TARGETS := $(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale $(CONFIGURED))
force-build-config:
ifneq ($(strip $(STALE_CONFIG_TARGETS)),)
$(STALE_CONFIG_TARGETS): force-build-config
endif
