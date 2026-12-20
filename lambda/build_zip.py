from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path("/asset")
output = Path("/tmp/lambda-deployment.zip")

with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for file in root.rglob("*"):
        if file.is_file():
            archive.write(file, file.relative_to(root))

total_size = sum(
    f.stat().st_size
    for f in root.rglob("*")
    if f.is_file()
)

print("ZIP created:", output)
print("Uncompressed size:", round(total_size / 1024 / 1024, 2), "MB")
print("ZIP size:", round(output.stat().st_size / 1024 / 1024, 2), "MB")