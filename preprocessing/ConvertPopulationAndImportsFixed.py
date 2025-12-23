import pandas as pd
import numpy as np

def convert_population():
    """Convert Population2.csv to country-year format, keeping only total population"""
    print("Converting Population2.csv...")
    
    try:
        # Read the file from MisformattedData folder, skipping metadata rows
        file_path = r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\MisformattedData\Population2.csv'
        df = pd.read_csv(file_path, skiprows=4)
        
        print(f"Original shape: {df.shape}")
        
        # Remove columns we don't need (keep Country Name and year columns)
        columns_to_keep = ['Country Name'] + [col for col in df.columns if col.isdigit() and len(col) == 4]
        df = df[columns_to_keep]
        
        # Rename Country Name to Country
        df.rename(columns={'Country Name': 'Country'}, inplace=True)
        
        # Filter out regional aggregates
        regional_keywords = ['Africa', 'Asia', 'Europe', 'America', 'World', 'income', 'OECD', 'Arab', 'Central', 'Eastern', 'Western', 'Southern', 'Northern', 'Small states', 'Least developed', 'income countries']
        
        # Create a mask for rows to keep
        mask = pd.Series([True] * len(df))
        for keyword in regional_keywords:
            mask = mask & (~df['Country'].str.contains(keyword, na=False, case=False))
        
        df = df[mask]
        
        print(f"After filtering regional aggregates: {df.shape}")
        print(f"Number of countries: {df['Country'].nunique()}")
        
        # Show sample countries
        print(f"Sample countries: {df['Country'].unique()[:10]}")
        
        # Save the converted file
        output_path = r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Population_converted.csv'
        df.to_csv(output_path, index=False)
        print(f"Saved: Population_converted.csv")
        
        # Show sample of the data
        print("\nSample of converted Population data:")
        print(df.head(3))
        
        return True
        
    except FileNotFoundError:
        print("Population2.csv file not found in MisformattedData folder")
        return False
    except Exception as e:
        print(f"Error converting Population2.csv: {e}")
        return False

def convert_imports():
    """Convert Imports.csv to country-year format"""
    print("\nConverting Imports.csv...")
    
    try:
        # Read the file from MisformattedData folder, skipping metadata rows
        file_path = r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\MisformattedData\Imports.csv'
        df = pd.read_csv(file_path, skiprows=4)
        
        print(f"Original shape: {df.shape}")
        
        # Remove columns we don't need (keep Country Name and year columns)
        columns_to_keep = ['Country Name'] + [col for col in df.columns if col.isdigit() and len(col) == 4]
        df = df[columns_to_keep]
        
        # Rename Country Name to Country
        df.rename(columns={'Country Name': 'Country'}, inplace=True)
        
        # Filter out regional aggregates
        regional_keywords = ['Africa', 'Asia', 'Europe', 'America', 'World', 'income', 'OECD', 'Arab', 'Central', 'Eastern', 'Western', 'Southern', 'Northern', 'Small states', 'Least developed', 'income countries']
        
        # Create a mask for rows to keep
        mask = pd.Series([True] * len(df))
        for keyword in regional_keywords:
            mask = mask & (~df['Country'].str.contains(keyword, na=False, case=False))
        
        df = df[mask]
        
        print(f"After filtering regional aggregates: {df.shape}")
        print(f"Number of countries: {df['Country'].nunique()}")
        
        # Show sample countries
        print(f"Sample countries: {df['Country'].unique()[:10]}")
        
        # Save the converted file
        output_path = r'c:\Users\moved\OneDrive\Desktop\2025 Fall semester\Data Mining\SemesterProject\Data\Imports_converted.csv'
        df.to_csv(output_path, index=False)
        print(f"Saved: Imports_converted.csv")
        
        # Show sample of the data
        print("\nSample of converted Imports data:")
        print(df.head(3))
        
        return True
        
    except FileNotFoundError:
        print("Imports.csv file not found in MisformattedData folder")
        return False
    except Exception as e:
        print(f"Error converting Imports.csv: {e}")
        return False

def main():
    """Main function to convert both files"""
    print("Converting Population.csv and Imports.csv to standard format...")
    print("=" * 60)
    
    # Convert Population
    pop_success = convert_population()
    
    # Convert Imports
    imports_success = convert_imports()
    
    print("\n" + "=" * 60)
    if pop_success and imports_success:
        print("Both conversions completed successfully!")
    elif pop_success:
        print("Population conversion completed. Imports conversion failed.")
    elif imports_success:
        print("Imports conversion completed. Population conversion failed.")
    else:
        print("Both conversions failed.")
    
    print("Converted files are saved with '_converted' suffix in the Data folder.")

if __name__ == "__main__":
    main()
