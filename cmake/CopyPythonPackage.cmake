# Preserve subpackages without copying a locally installed library or bytecode.
file(
    COPY "${SOURCE}/"
    DESTINATION "${DESTINATION}"
    FILES_MATCHING
    PATTERN "*.py"
    PATTERN "*.pyi"
    PATTERN "py.typed"
    PATTERN "__pycache__" EXCLUDE)
