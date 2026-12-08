#!/bin/sh
# Build the IEEE Access version (pdfLaTeX from TinyTeX; the template's class and fonts are in ieeeaccess/).
cd "$(dirname "$0")"
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$PATH"
export TEXINPUTS=".:./ieeeaccess//:" TFMFONTS=".:./ieeeaccess//:" T1FONTS=".:./ieeeaccess//:" TEXFONTMAPS=".:./ieeeaccess//:"
pdflatex -interaction=nonstopmode paper_phase2_access.tex >/dev/null
bibtex paper_phase2_access >/dev/null
pdflatex -interaction=nonstopmode paper_phase2_access.tex >/dev/null
pdflatex -interaction=nonstopmode paper_phase2_access.tex | grep -E "^!|Warning: (Citation|Reference)|Overfull" | sort -u
