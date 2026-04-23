import pandas as pd
import numpy as np

def parse_and_validate_csv(file, price_col='Close'):

    try:
        df = pd.read_csv(file)
        
        date_col = None
        for col in df.columns:
            if 'date' in col.lower() or 'timestamp' in col.lower() or 'time' in col.lower():
                date_col = col
                break
                
        if date_col is None:
            return None, "Error: Could not automatically detect a Date or Timestamp column in the dataset."
            
        if price_col not in df.columns:
            found = False
            for col in df.columns:
                if price_col.lower() == col.lower():
                    price_col = col
                    found = True
                    break
            
            if not found:
                return None, f"Error: Could not find the '{price_col}' column in the dataset."

        df = df[[date_col, price_col]].copy()
        
        df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
        if df[date_col].isna().all():
            return None, "Error: Could not parse dates in the Date/Timestamp column."
            
        df.dropna(subset=[date_col], inplace=True)
        
        df.rename(columns={date_col: 'Date', price_col: 'Price'}, inplace=True)
        
        if df['Price'].dtype == 'O':
            df['Price'] = df['Price'].astype(str).str.replace(',', '')
        df['Price'] = pd.to_numeric(df['Price'], errors='coerce')
        
        df.sort_values(by='Date', inplace=True)
        
        df.drop_duplicates(subset='Date', keep='last', inplace=True)
        
        df.set_index('Date', inplace=True)
        

        df = df.asfreq('D')
        df['Price'] = df['Price'].ffill()
        
        df.dropna(inplace=True)
        
        df.reset_index(inplace=True)
        
        return df, None
        
    except Exception as e:
        return None, f"An unexpected error occurred while parsing the CSV: {str(e)}"


def add_technical_indicators(df, sma_window=30, ema_window=30):
    df_copy = df.copy()
    df_copy[f'SMA_{sma_window}'] = df_copy['Price'].rolling(window=sma_window).mean()
    df_copy[f'EMA_{ema_window}'] = df_copy['Price'].ewm(span=ema_window, adjust=False).mean()
    return df_copy
