"""DocOCR core algorithms (model-independent).

This package is the ``ocr-algorithms`` module boundary of docs/ARCHITECTURE.md §7:
image preprocessing and coordinate transforms, DB detection post-processing (contours,
minimum-area rectangles, unclip), text cropping (perspective transform), recognition
pre-processing, CTC decoding (greedy / prefix beam search / forward algorithm), and OCR
post-processing (ordering, de-duplication, Unicode normalization).

Rules:
* No inference runtime here (no onnxruntime / torch / paddle). Model execution lives in
  ``document_intelligence.adapters.ocr``; this package only transforms arrays.
* numpy / OpenCV are imported lazily inside functions (package-wide rule enforced by
  ``tests/unit/test_architecture_rules.py``), so ``import document_intelligence`` never needs
  them.
* Only ``document_intelligence.schemas`` may be imported from the rest of the project.
"""
