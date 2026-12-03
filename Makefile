# Code for "Attention-Limited Reward Learning" (AAAI-27).
#   make data          fetch and checksum the two public datasets (~180 MB)
#   make all           run both case studies, then check the paper's numbers
#   make check         check the paper's numbers against whatever is in results/
#   make aaai-figures  copies of figures/*.pdf with text converted to outlines,
#                      as included in the AAAI proceedings (needs Ghostscript)
PYTHON ?= python3
GS ?= gs
FIGS = fig_arena fig_attention

.PHONY: all data arena domains attention check aaai-figures clean

all: arena domains attention check

data:
	$(PYTHON) scripts/download_data.py

arena:
	$(PYTHON) scripts/case_study_1_arena.py

domains:
	$(PYTHON) scripts/case_study_1_domains.py

attention:
	$(PYTHON) scripts/case_study_2_attention.py

check:
	$(PYTHON) scripts/check_paper_numbers.py

# AAAI does not accept Type 3 fonts, which matplotlib's PDF backend embeds by
# default; converting the text to outlines changes nothing that is drawn.
aaai-figures:
	mkdir -p figures/aaai
	for f in $(FIGS); do \
	  $(GS) -q -o figures/aaai/$$f.pdf -sDEVICE=pdfwrite -dNoOutputFonts \
	    -dCompatibilityLevel=1.5 figures/$$f.pdf || exit 1; \
	done

# Removes generated output but never the downloaded data.
clean:
	rm -rf alrl/__pycache__ scripts/__pycache__ figures/aaai
