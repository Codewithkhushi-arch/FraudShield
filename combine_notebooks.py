import json
import os

from generate_notebooks import eda_cells, prep_cells, modelling_cells, evaluation_cells, create_notebook

# Combine all cells together
combined_cells = []
combined_cells.append(("markdown", "# 🏆 Complete Credit Card Fraud Detection Pipeline\nThis notebook combines EDA, Preprocessing, Modelling, and Evaluation into a single runnable flow."))
combined_cells.extend(eda_cells[1:]) # skip the EDA title
combined_cells.extend(prep_cells)
combined_cells.extend(modelling_cells)
combined_cells.extend(evaluation_cells)

os.makedirs('notebooks', exist_ok=True)
create_notebook('notebooks/00_complete_project.ipynb', combined_cells)
print("Combined notebook created successfully as notebooks/00_complete_project.ipynb")
