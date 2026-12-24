from pypdf import PdfReader

reader = PdfReader("sample.pdf")

all_text = []
for page in reader.pages:
    text = page.extract_text()
    if text:
        all_text.append(text)

full_text = "\n".join(all_text)

with open("extracted.txt", "w", encoding="utf-8") as f:
    f.write(full_text)

print(f"Extracted {len(full_text)} characters to extracted.txt")
print(f"First 300 characters:\n{full_text[:300]}")