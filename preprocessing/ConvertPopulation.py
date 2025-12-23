import pandas as pd
import numpy as np

def convert_population():
    print("Converting Population.csv...")
    
    #Read
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Population.csv', 
                     low_memory=False, dtype=str)
    
    print(f"Original shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    if 'Type' in df.columns: #Filter countries
        df = df[df['Type'] == 'Country']
        print(f"After filtering for countries: {df.shape}")
    
    #Select relevant columns
    country_col = 'Region, subregion, country or area *'
    year_col = 'Year'
    pop_col = 'Total Population, as of 1 July (thousands)'
    
    if all(col in df.columns for col in [country_col, year_col, pop_col]):
        #Create subset
        subset_df = df[[country_col, year_col, pop_col]].copy()
        subset_df.rename(columns={country_col: 'Country'}, inplace=True)
        
        #Clean data
        subset_df['Year'] = pd.to_numeric(subset_df['Year'], errors='coerce')
        subset_df[pop_col] = pd.to_numeric(subset_df[pop_col], errors='coerce')
        
        #Remove rows with NaN in Year or Population
        subset_df = subset_df.dropna(subset=['Year', pop_col])
        
        #Filter for reasonable year range
        subset_df = subset_df[(subset_df['Year'] >= 1950) & (subset_df['Year'] <= 2030)]
        
        print(f"After cleaning data: {subset_df.shape}")
        print(f"Year range: {subset_df['Year'].min()} to {subset_df['Year'].max()}")
        print(f"Number of countries: {subset_df['Country'].nunique()}")
        
        #Create table
        pivot_df = subset_df.pivot_table(
            index='Country',
            columns='Year',
            values=pop_col,
            aggfunc='first'
        )
        
        pivot_df.reset_index(inplace=True)
        
        print(f"Final pivot table shape: {pivot_df.shape}")
        
        #Save
        pivot_df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Population_converted.csv', index=False)
        print("Saved: Population_converted.csv")
        
    else:
        print(f"Could not find expected columns in Population.csv")
        print(f"Available columns: {list(df.columns)}")

if __name__ == "__main__":
    convert_population()
