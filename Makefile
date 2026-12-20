SHELL := /bin/bash
.DEFAULT_GOAL := help
.PHONY: viewcoverage coverage coverage-setup setup help install uninstall diagrams buildr buildd test clean updatebadge doc doc-install clean-test debug release conan-create conan-upload conan-clean sample golden asan-setup test-asan tsan-setup test-tsan

f_release = build_Release
f_debug = build_Debug
version := $(shell grep -A2 "^project" CMakeLists.txt | sed -n 's/.*VERSION \([0-9.]*\).*/\1/p' | head -1)
f_coverage = build_Coverage
f_asan = build_Asan
f_tsan = build_Tsan
f_diagrams = diagrams
app_targets = bayesnet
test_targets = TestBayesNet
clang-uml = clang-uml
plantuml = plantuml
gcovr ?= gcovr
ifeq ($(shell uname -s),Darwin)
gcovr_gcov ?= xcrun llvm-cov gcov
else
gcovr_gcov ?= gcov
endif
dot = dot
docsrcdir = docs/manual
mansrcdir = docs/man3
mandestdir = /usr/local/share/man
sed_command_link = 's/e">LCOV -/e"><a href="https:\/\/rmontanana.github.io\/bayesnet">Back to manual<\/a> LCOV -/g'
sed_command_diagram = 's/Diagram"/Diagram" width="100%" height="100%" /g'
# Set the number of parallel jobs to the number of available processors minus 7
CPUS := $(shell getconf _NPROCESSORS_ONLN 2>/dev/null \
                 || nproc --all 2>/dev/null \
                 || sysctl -n hw.ncpu)
JOBS := $(shell n=$(CPUS); [ $${n} -gt 7 ] && echo $$((n-7)) || echo 1)

# Colors for output
GREEN = \033[0;32m
YELLOW = \033[1;33m
RED = \033[0;31m
NC = \033[0m # No Color

# Takes the build directory to clear, so that running one test target never
# invalidates the other one's binary: they are separate trees now, and forcing a
# relink of the build you did not ask for is pure waste on a machine without ccache.
define ClearTestsIn
	@for t in $(test_targets); do \
		if [ -f $(1)/tests/$$t ]; then \
			echo ">>> Removing $(1)/tests/$$t..." ; \
			rm -f $(1)/tests/$$t ; \
		fi ; \
	done
	@# Stale .gcda from a previous run make the next one spew "cannot merge
	@# previous GCDA file" for every object and hide the test output.
	@if test -d $(1) ; then find $(1) -name "*.gcda" -delete ; fi
endef

# $(3) carries the -D flags verbatim, so a target can pass more than one. Spelling
# them out beats "-D$(3)" with the names inside: that collapsed two definitions into
# one, leaving ENABLE_TESTING set to the string "ON -DENABLE_COVERAGE=ON" and
# ENABLE_COVERAGE never set at all.
define setup_target
	@echo ">>> Setup the project for $(1)..."
	@if [ -d $(2) ]; then rm -fr $(2); fi
	@conan install . --build=missing -of $(2) -s build_type=$(1)
	@cmake -S . -B $(2) -DCMAKE_TOOLCHAIN_FILE=$(2)/build/$(1)/generators/conan_toolchain.cmake -DCMAKE_BUILD_TYPE=$(1) $(3)
	@echo ">>> Will build using $(JOBS) parallel jobs"
	@echo ">>> Done"
endef

# A build folder is reused only while it is valid: it is set up again if it does
# not exist or if conanfile.py is newer than the toolchain that Conan wrote in
# it, which means that the dependencies it was configured with may be others.
# CMake takes care of the changes of CMakeLists.txt on its own.
# $(1) folder, $(2) build type, $(3) setup target
define ensure_setup
	@if [ ! -d $(1) ]; then \
		$(MAKE) $(3); \
	elif [ ! -f $(1)/build/$(2)/generators/conan_toolchain.cmake ] || [ conanfile.py -nt $(1)/build/$(2)/generators/conan_toolchain.cmake ]; then \
		echo ">>> $(1) was set up before the last change of conanfile.py: setting it up again..."; \
		$(MAKE) $(3); \
	fi
endef

define status_file_folder
	@if [ -d $(1) ]; then \
		st1=" ✅ $(GREEN)"; \
	else \
		st1=" ❌ $(RED)"; \
	fi; \
	if [ -f $(1)/libbayesnet.a ]; then \
		st2=" ✅ $(GREEN)"; \
	else \
		st2=" ❌ $(RED)"; \
	fi; \
	printf "  $(YELLOW)$(2):$(NC) $$st1 Folder $(NC)  $$st2 Library $(NC)\n"
endef

setup: ## Install dependencies for tests and coverage
	@if [ "$(shell uname)" = "Darwin" ]; then \
		brew install gcovr; \
	fi
	@if [ "$(shell uname)" = "Linux" ]; then \
		sudo dnf install gcovr;\
	fi
	@echo "* You should install plantuml & graphviz for the diagrams"

clean: ## Clean the project
	@echo ">>> Cleaning the project..."
	@if test -f CMakeCache.txt ; then echo "- Deleting CMakeCache.txt"; rm -f CMakeCache.txt; fi
	@for folder in $(f_release) $(f_debug) $(f_coverage) $(f_asan) $(f_tsan) vpcpkg_installed install_test ; do \
		if test -d "$$folder" ; then \
			echo "- Deleting $$folder folder" ; \
			rm -rf "$$folder"; \
		fi; \
	done
	@$(MAKE) clean-test
	@echo ">>> Done";

# Build targets
# =============

debug: ## Setup debug version using Conan
	@$(call setup_target,"Debug","$(f_debug)",-DENABLE_TESTING=ON)

release: ## Setup release version using Conan
	@$(call setup_target,"Release","$(f_release)",-DENABLE_TESTING=OFF)

coverage-setup: ## Setup the instrumented build used by make coverage
	@$(call setup_target,"Debug","$(f_coverage)",-DENABLE_TESTING=ON -DENABLE_COVERAGE=ON)

asan-setup: ## Setup the build with ASan and UBSan used by make test-asan
	@$(call setup_target,"Debug","$(f_asan)",-DENABLE_TESTING=ON -DENABLE_SANITIZERS=ON)

tsan-setup: ## Setup the build with ThreadSanitizer used by make test-tsan
	@$(call setup_target,"Debug","$(f_tsan)",-DENABLE_TESTING=ON -DENABLE_TSAN=ON)

buildd: ## Build the debug && test targets
	@cmake --build $(f_debug) --config Debug -t $(app_targets) --parallel $(JOBS)
	@cmake --build $(f_debug) -t $(test_targets) --parallel $(JOBS)

buildr: ## Build the release targets
	@cmake --build $(f_release) --config Release -t $(app_targets) --parallel $(JOBS)

buildt: ## Build the test targets
	@cmake --build $(f_debug) --config Debug -t $(test_targets) --parallel $(JOBS)


# Install targets
# ===============

uninstall: ## Uninstall library
	@echo ">>> Uninstalling BayesNet...";
	xargs rm < $(f_release)/install_manifest.txt
	@echo ">>> Done";

prefix = "/usr/local"
install: ## Install library
	@echo ">>> Installing BayesNet...";
	@cmake --install $(f_release) --prefix $(prefix)
	@echo ">>> Done";


# Test targets
# ============

clean-test: ## Clean the tests info of both test builds
	@echo ">>> Cleaning BayesNet tests...";
	$(call ClearTestsIn,$(f_debug))
	$(call ClearTestsIn,$(f_coverage))
	@echo ">>> Done";

# detect_leaks=1 is already the default on Linux; it is spelled out because
# LeakSanitizer does not exist on macOS arm64, where it has to be 0.
ifeq ($(shell uname -s),Darwin)
asan_options ?= detect_leaks=0
else
asan_options ?= detect_leaks=1
endif
opt = ""
test: ## Run tests (opt="-s") to verbose output the tests, (opt="-c='Test Maximum Spanning Tree'") to run only that section
	@echo ">>> Running BayesNet tests...";
	$(call ClearTestsIn,$(f_debug))
	@cmake --build $(f_debug) -t $(test_targets) --parallel $(JOBS)
	@for t in $(test_targets); do \
		echo ">>> Running $$t...";\
		if [ -f $(f_debug)/tests/$$t ]; then \
			cd $(f_debug)/tests ; \
			./$$t $(opt) ; \
			cd ../.. ; \
		fi ; \
	done
	@echo ">>> Done";

test-asan: ## Build and run the tests with ASan and UBSan (opt="[Network]" to run only that category)
	@echo ">>> Running BayesNet tests with sanitizers..."
	$(call ensure_setup,$(f_asan),Debug,asan-setup)
	@cmake --build $(f_asan) -t $(test_targets) --parallel $(JOBS)
	@cd $(f_asan)/tests && ASAN_OPTIONS=$(asan_options) UBSAN_OPTIONS=print_stacktrace=1 ./TestBayesNet $(opt)
	@echo ">>> Done";

# tsan_options="halt_on_error=1 suppressions=<file>" adds a list of suppressions
tsan_options ?= halt_on_error=1
test-tsan: ## Build and run the tests with ThreadSanitizer (opt="[Counts]" to run only that category)
	@echo ">>> Running BayesNet tests with ThreadSanitizer..."
	$(call ensure_setup,$(f_tsan),Debug,tsan-setup)
	@cmake --build $(f_tsan) -t $(test_targets) --parallel $(JOBS)
	@cd $(f_tsan)/tests && TSAN_OPTIONS="$(tsan_options)" ./TestBayesNet $(opt)
	@echo ">>> Done";

golden: ## Regenerate the golden regression files (tests/data/golden). Only when a change of behaviour is intended!
	@echo ">>> Regenerating golden files...";
	@cmake --build $(f_debug) -t $(test_targets) --parallel $(JOBS)
	@cd $(f_debug)/tests && GOLDEN_GENERATE=1 ./TestBayesNet "[Golden]"
	@echo ">>> Done. Review the diff of tests/data/golden before committing.";

coverage: ## Build the instrumented tests, run them and generate the report
	@echo ">>> Building tests with coverage..."
	@which $(gcovr) >/dev/null || (echo ">>> Please install gcovr (make setup)"; exit 1)
	$(call ensure_setup,$(f_coverage),Debug,coverage-setup)
	$(call ClearTestsIn,$(f_coverage))
	@cmake --build $(f_coverage) -t $(test_targets) --parallel $(JOBS)
	@echo ">>> Running instrumented tests..."
	@for t in $(test_targets); do \
		if [ -f $(f_coverage)/tests/$$t ]; then \
			cd $(f_coverage)/tests ; \
			./$$t ; \
			cd ../.. ; \
		fi ; \
	done
	@echo ">>> Building report..."
	@mkdir -p $(f_coverage)/tests/coverage
	@$(gcovr) --root . --object-directory $(f_coverage) \
		--gcov-executable "$(gcovr_gcov)" \
		--filter '$(CURDIR)/bayesnet/' \
		--exclude '$(CURDIR)/bayesnet/utils/loguru.*' \
		--merge-lines \
		--html-details $(f_coverage)/tests/coverage/index.html \
		--print-summary --lcov $(f_coverage)/tests/coverage.info \
		$(f_coverage)
	@$(MAKE) updatebadge
	@echo ">>> Done";	

viewcoverage: ## View the html coverage report
	@which $(gcovr) >/dev/null || (echo ">>> Please install gcovr (make setup)"; exit 1)
	@if [ ! -d $(docsrcdir)/coverage ]; then mkdir -p $(docsrcdir)/coverage; fi
	@if [ ! -f $(f_coverage)/tests/coverage/index.html ]; then \
		echo ">>> No gcovr HTML report found. Run make coverage first!"; \
		exit 1; \
	fi
	@cp -R $(f_coverage)/tests/coverage/. $(docsrcdir)/coverage/
	@xdg-open $(docsrcdir)/coverage/index.html || open $(docsrcdir)/coverage/index.html 2>/dev/null
	@echo ">>> Done";

updatebadge: ## Update the coverage badge in README.md
	@which python3 >/dev/null || (echo ">>> Please install Python 3"; exit 1)
	@if [ ! -f $(f_coverage)/tests/coverage.info ]; then \
		echo ">>> No coverage.info file found. Run make coverage first!"; \
		exit 1; \
	fi
	@echo ">>> Updating coverage badge..."
	@env python3 update_coverage.py $(f_coverage)/tests
	@echo ">>> Done";

# Documentation targets
# =====================

doc: ## Generate documentation
	@echo ">>> Generating documentation..."
	@cmake --build $(f_release) -t doxygen
	@cp -rp diagrams $(docsrcdir)
	@
	@if [ "$(shell uname)" = "Darwin" ]; then \
		sed -i "" $(sed_command_link) $(docsrcdir)/coverage/index.html ; \
		sed -i "" $(sed_command_diagram) $(docsrcdir)/index.html ; \
	else \
		sed -i $(sed_command_link) $(docsrcdir)/coverage/index.html ; \
		sed -i $(sed_command_diagram) $(docsrcdir)/index.html ; \
	fi
	@echo ">>> Done";

diagrams: ## Create an UML class diagram & dependency of the project (diagrams/BayesNet.png)
	@echo ">>> Creating diagrams..."
	@which $(plantuml) || (echo ">>> Please install plantuml"; exit 1)
	@which $(dot) || (echo ">>> Please install graphviz"; exit 1)
	@which $(clang-uml) || (echo ">>> Please install clang-uml"; exit 1)
	@export PLANTUML_LIMIT_SIZE=16384
	@echo ">>> Creating UML class diagram of the project...";
	@$(clang-uml) -p 
	@cd $(f_diagrams); \
	$(plantuml) -tsvg BayesNet.puml
	@echo ">>> Creating dependency graph diagram of the project...";
	$(MAKE) debug
	cd $(f_debug) && cmake .. --graphviz=dependency.dot 
	@$(dot) -Tsvg $(f_debug)/dependency.dot.BayesNet -o $(f_diagrams)/dependency.svg
	@echo ">>> Done";

docdir = ""
doc-install: ## Install documentation
	@echo ">>> Installing documentation..."
	@if [ "$(docdir)" = "" ]; then \
		echo "docdir parameter has to be set when calling doc-install, i.e. docdir=../bayesnet_help"; \
		exit 1; \
	fi
	@if [ ! -d $(docdir) ]; then \
		@$(MAKE) doc; \
	fi
	@cp -rp $(docsrcdir)/* $(docdir)
	@sudo cp -rp $(mansrcdir) $(mandestdir)
	@echo ">>> Done";

# Conan package manager targets
# =============================

conan-create: ## Create Conan package
	@echo ">>> Creating Conan package..."
	@conan create . --build=missing -tf "" -s:a build_type=Release
	@conan create . --build=missing -tf "" -s:a build_type=Debug -o "&:enable_coverage=False" -o "&:enable_testing=False"
	@echo ">>> Done"

conan-upload: ## Upload the created packages to the Cimmeria remote
	@if [ -z "$(version)" ]; then echo ">>> Could not read the version from CMakeLists.txt"; exit 1; fi; \
	if ! conan remote list | grep -q "Cimmeria"; then \
		echo ">>> Remote 'Cimmeria' is not configured. To set it up:"; \
		echo "    conan remote add Cimmeria https://conan.rmontanana.es/artifactory/api/conan/Cimmeria"; \
		echo "    conan remote login Cimmeria <username>"; \
		exit 1; \
	fi; \
	echo ">>> Uploading bayesnet/$(version) to Cimmeria..."; \
	conan upload bayesnet/$(version) --remote=Cimmeria; \
	echo ">>> Done"

conan-clean: ## Remove the bayesnet package from the Conan cache and clean build folders
	@echo ">>> Removing bayesnet from the Conan cache and cleaning build folders..."
	@conan remove "bayesnet/*" --confirm
	@if test -d "$(f_release)" ; then rm -rf "$(f_release)"; fi
	@if test -d "$(f_debug)" ; then rm -rf "$(f_debug)"; fi
	@echo ">>> Done"

fname = "tests/data/iris.arff"
model = "TANLd"
build_type = "Debug"
sample: ## Build sample with Conan
	@echo ">>> Building Sample with Conan...";
	@if [ -d ./sample/build ]; then rm -rf ./sample/build; fi
	@cd sample && conan install . --output-folder=build --build=missing -s build_type=$(build_type) -o "&:enable_coverage=False" -o "&:enable_testing=False"
	@cd sample && cmake -B build -S . -DCMAKE_BUILD_TYPE=$(build_type) -DCMAKE_TOOLCHAIN_FILE=build/conan_toolchain.cmake && \
	cmake --build build -t bayesnet_sample --parallel $(JOBS)
	sample/build/bayesnet_sample $(fname) $(model)
	@echo ">>> Done";

info: ## Show project information
	@version=$$(grep -A1 "project(bayesnet" CMakeLists.txt | grep "VERSION" | sed 's/.*VERSION \([0-9.]*\).*/\1/'); \
	printf "$(GREEN)BayesNet Library: $(YELLOW)ver. $$version$(NC)\n"
	@echo ""
	@printf "$(GREEN)Project folders:$(NC)\n"
	$(call status_file_folder, $(f_release), "Build\ Release")
	$(call status_file_folder, $(f_debug), "Build\ Debug\ \ ")
	@echo ""
	@printf "$(GREEN)Build commands:$(NC)\n"
	@printf "   $(YELLOW)make release && make buildr$(NC) - Build library for release\n"
	@printf "   $(YELLOW)make debug && make buildd$(NC)   - Build library for debug\n"
	@printf "   $(YELLOW)make buildt$(NC)                 - Build the test targets\n"
	@printf "   $(YELLOW)make test$(NC)                   - Build & Run tests\n"
	@printf "   $(YELLOW)make coverage$(NC)               - Build & Run instrumented tests + report\n"
	@printf "   $(YELLOW)Usage:$(NC) make help\n"
	@echo ""
	@printf "   $(YELLOW)Parallel Jobs:   $(GREEN)$(JOBS)$(NC)\n"

# Help target
# ===========
help: ## Show help message
	@IFS=$$'\n' ; \
	help_lines=(`fgrep -h "##" $(MAKEFILE_LIST) | fgrep -v fgrep | sed -e 's/\\$$//' | sed -e 's/##/:/'`); \
	printf "%s\n\n" "Usage: make [task]"; \
	printf "%-20s %s\n" "task" "help" ; \
	printf "%-20s %s\n" "------" "----" ; \
	for help_line in $${help_lines[@]}; do \
		IFS=$$':' ; \
		help_split=($$help_line) ; \
		help_command=`echo $${help_split[0]} | sed -e 's/^ *//' -e 's/ *$$//'` ; \
		help_info=`echo $${help_split[2]} | sed -e 's/^ *//' -e 's/ *$$//'` ; \
		printf '\033[36m'; \
		printf "%-20s %s" $$help_command ; \
		printf '\033[0m'; \
		printf "%s\n" $$help_info; \
	done
