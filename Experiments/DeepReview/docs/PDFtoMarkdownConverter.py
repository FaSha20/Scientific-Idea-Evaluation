# from mineru import PDF  # or from magic_pdf import PDF depending on version

# # load a PDF
# pdf = PDF("//home//fshahhosseini//deepReview//virSci.pdf")

# # convert to markdown (or extract text)
# md = pdf.to_md()

# # or get plain text
# text = pdf.to_text()

# print(text)

# with open(".//output.txt", "w", encoding="utf-8") as f:
#     f.write(text)

import os
from magic_pdf.pipe.UNIPipe import UNIPipe
from magic_pdf.rw.DiskReaderWriter import DiskReaderWriter
from magic_pdf.tools.common import do_parse, prepare_env