import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from preprocessing.filtering_interpolation.signal_postprocessing import replace_missing
from preprocessing.filtering_interpolation.signal_plotting import find_missing_segments_indices
from preprocessing.data_loss_histogram import load_gap_data
from preprocessing.settings import (
    DYAD_NUMBER_COLUMN,
    GAP_DURATION_COLUMN,
    GAP_INFANT_SHEET,
    GAP_PARENT_SHEET,
    GAP_THRESHOLD_FRAMES,
    GAP_WORKBOOK as EXCEL_PATH,
)



'''
Developing an exclusion criteria 
'''


def plot_gap_distribution(gap_data_df: pd.DataFrame, dyad_number: int, subject_label: str, gap_threshold_frames: int):
    
    dyad_gap_data = gap_data_df[gap_data_df[DYAD_NUMBER_COLUMN] == dyad_number]
    dyad_gap_frames = dyad_gap_data[GAP_DURATION_COLUMN].dropna()
    
    num_bins = dyad_gap_data[GAP_DURATION_COLUMN].max()
    median_gap = dyad_gap_data[GAP_DURATION_COLUMN].median()
    mean_gap = dyad_gap_data[GAP_DURATION_COLUMN].mean()
    
    print(f"Median Gap Duration: {median_gap}")
    print(f"Mean Gap Duration: {mean_gap}")
    
    plt.hist(dyad_gap_frames, bins=num_bins, color='red', alpha=0.6, linewidth=0.5)
    plt.title(f"Distribution of Missing Gaps in {subject_label} of Dyad {dyad_number} (bins={num_bins}, threshold={gap_threshold_frames})", fontweight="bold")
    plt.ylabel("Number of Gaps")
    plt.xlim(1, num_bins)
    plt.axvline(x=gap_threshold_frames, color='grey', linestyle='--', linewidth=0.8, label=f'Threshold={GAP_THRESHOLD_FRAMES}')

    plt.tight_layout()
    plt.legend(fontsize=10)
    plt.show()
    

def main():
    
    infant_df, parent_df = load_gap_data(EXCEL_PATH, GAP_INFANT_SHEET, GAP_PARENT_SHEET)
    
    # Plot gap disctribution for infant of dyad 112
    plot_gap_distribution(infant_df, 112, "Infant", GAP_THRESHOLD_FRAMES)
    # plot_gap_distribution(parent_df, 78, "Parent", GAP_THRESHOLD_FRAMES)
    
if __name__ == "__main__":
    main()
    

    

    

    
    
    

