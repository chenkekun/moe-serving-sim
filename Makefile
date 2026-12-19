.PHONY: help verify test clean

help:
	@echo "Targets:"
	@echo "  verify  run the full verification suite"
	@echo "  test    alias for verify"
	@echo "  clean   remove local caches"

test: verify

verify:
	python verify_all.py

clean:
	@rm -rf __pycache__ demos/__pycache__
