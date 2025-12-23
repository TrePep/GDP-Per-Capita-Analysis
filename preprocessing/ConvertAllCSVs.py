import pandas as pd
import os
import numpy as np

def convert_average_years_schooling():
    print("Converting average-years-of-schooling.csv...")
    
    #Read tbe file
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\average-years-of-schooling.csv')
    
    #Filter regional terms
    df = df[~df['Entity'].str.contains('Africa|Asia|Europe|North America|South America|Oceania|World', na=False)]
    
    #Table with countries as rows and years as columns
    pivot_df = df.pivot_table(
        index='Entity', 
        columns='Year', 
        values='Average years of schooling',
        aggfunc='first'
    )

    pivot_df.reset_index(inplace=True) #Reset index to make Entity a column
    pivot_df.rename(columns={'Entity': 'Country'}, inplace=True) #Rename Entity to Country
    
    #Save the file
    pivot_df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\average-years-of-schooling_converted.csv', index=False)
    print("Saved: average-years-of-schooling_converted.csv")

def convert_energy_consumption():
    print("Converting EneryConsumptionPerCapita.csv...")
    
    #Read the file
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\EneryConsumptionPerCapita.csv')
    
    #Filter regional terms
    df = df[~df['Entity'].str.contains('Africa|Asia|Europe|North America|South America|Oceania|World', na=False)]
    
    #Table with countries as rows and years as columns
    pivot_df = df.pivot_table(
        index='Entity', 
        columns='Year', 
        values='Primary energy consumption per capita (kWh/person)',
        aggfunc='first'
    )
    
    pivot_df.reset_index(inplace=True) #Reset index to make Entity a column
    pivot_df.rename(columns={'Entity': 'Country'}, inplace=True)
    
    #Save
    pivot_df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\EneryConsumptionPerCapita_converted.csv', index=False)
    print("Saved: EneryConsumptionPerCapita_converted.csv")

def convert_life_expectancy():
    print("Converting life-expectancy.csv...")
    
    # Read the file
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\life-expectancy.csv')
    
    #Filter regional terms
    df = df[~df['Entity'].str.contains('Africa|Asia|Europe|North America|South America|Oceania|World', na=False)]
    
    #Table with countries as rows and years as columns
    pivot_df = df.pivot_table(
        index='Entity', 
        columns='Year', 
        values='Period life expectancy at birth',
        aggfunc='first'
    )
    
    pivot_df.reset_index(inplace=True) #Reset index to make Entity a column
    pivot_df.rename(columns={'Entity': 'Country'}, inplace=True)
    
    #Save
    pivot_df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\life-expectancy_converted.csv', index=False)
    print("Saved: life-expectancy_converted.csv")

def convert_world_bank_format(filename, indicator_column_name):
    print(f"Converting {filename}...")
    
    file_path = rf'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\{filename}'
    
    #Read the file, skipping the first few metadata rows
    df = pd.read_csv(file_path, skiprows=4)
    
    #Remove unnecessary columns
    columns_to_keep = ['Country Name'] + [col for col in df.columns if col.isdigit() or (len(col) == 4 and col.isdigit())]
    df = df[columns_to_keep]
    
    df.rename(columns={'Country Name': 'Country'}, inplace=True) #Rename Country Name to Country
    
    #Filter regional terms
    regional_keywords = ['Africa', 'Asia', 'Europe', 'America', 'World', 'income', 'OECD', 'Arab', 'Central', 'Eastern', 'Western', 'Southern', 'Northern']
    for keyword in regional_keywords:
        df = df[~df['Country'].str.contains(keyword, na=False)]
    
    #Save
    output_filename = filename.replace('.csv', '_converted.csv')
    df.to_csv(rf'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\{output_filename}', index=False)
    print(f"Saved: {output_filename}")

def convert_expenditure():
    print("Converting Expenditure.csv...")
    
    #Read
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Expenditure.csv')
    
    df.rename(columns={df.columns[0]: 'Country'}, inplace=True) #Rename first column to Country
    
    df = df.dropna(subset=['Country']) #Drop rows where Country is NaN
    df = df[df['Country'] != '']
    
    #Filter regional terms
    regional_keywords = ['Africa', 'Asia', 'Europe', 'America', 'World', 'income', 'OECD', 'Arab', 'Central', 'Eastern', 'Western', 'Southern', 'Northern']
    for keyword in regional_keywords:
        df = df[~df['Country'].str.contains(keyword, na=False)]
    
    #Save
    df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Expenditure_converted.csv', index=False)
    print("Saved: Expenditure_converted.csv")

def convert_population():
    print("Converting Population.csv...")
    
    #Read
    df = pd.read_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Population.csv')
    
    if 'Type' in df.columns:
        df = df[df['Type'] == 'Country'] #Filter for countries only (Type = 'Country')
    
    country_col = 'Region, subregion, country or area *' #Column names
    year_col = 'Year'
    pop_col = 'Total Population, as of 1 July (thousands)'
    
    if all(col in df.columns for col in [country_col, year_col, pop_col]):
        subset_df = df[[country_col, year_col, pop_col]].copy() #Create a subset with the columns needed
        subset_df.rename(columns={country_col: 'Country'}, inplace=True)
        
        pivot_df = subset_df.pivot_table(
            index='Country',
            columns=year_col,
            values=pop_col,
            aggfunc='first'
        )
        
        pivot_df.reset_index(inplace=True) #Reset index and make Country a column
        
        #Save
        pivot_df.to_csv(r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Population_converted.csv', index=False)
        print("Saved: Population_converted.csv")
    else:
        print("Could not find expected columns in Population.csv")

def main():
    print("Starting CSV conversion process...")
    print("=" * 50)
    
    try:
        convert_average_years_schooling()
        print()
        
        convert_energy_consumption()
        print()
        
        convert_life_expectancy()
        print()
        
        convert_world_bank_format('GDP.csv', 'GDP (current US$)')
        print()
        
        convert_world_bank_format('Poverty.csv', 'Imports of goods and services (% of GDP)')
        print()
        
        convert_world_bank_format('Exports.csv', 'Exports of goods and services (% of GDP)')
        print()
        
        convert_expenditure()
        print()
        
        convert_population()
        print()
        
        print("=" * 50)
        print("All CSV conversions completed successfully!")
        print("Converted files are saved with '_converted' suffix in the Data folder.")
        
    except Exception as e:
        print(f"An error occurred: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
