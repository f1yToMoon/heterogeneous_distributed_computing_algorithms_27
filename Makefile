projects := super-boring-task reduce-scan filter ray-tracing sph
.PHONY: all $(projects) check bench report clean
all: $(projects)
$(projects):
	$(MAKE) -C $@
check: all
	python3 tests.py
bench: all
	python3 benchmark.py
report:
	@mkdir -p build/report
	latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/report report.tex
	cp build/report/report.pdf report.pdf
clean:
	@for project in $(projects); do $(MAKE) -C $$project clean || exit; done
