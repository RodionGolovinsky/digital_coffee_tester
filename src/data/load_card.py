from pandas_ods_reader import read_ods


def load_card(path_ods_file: str, sheet_number: int = 3):
    df = read_ods(path_ods_file, sheet_number)
    df.rename({'№': 'sample_id'}, inplace=True, axis=1)
    digital_columns = ['балл_букет', 'балл_аромат', 'балл_послевкусие', 'Интенсивность_кислотности', 'балл_кислотность',
                       'Интенсивность_сладости', 'балл_сладость', 'Интенсивность_горечи', 'балл_горечь', 'балл_тело']
    for col in df.columns.values:
        if 'unnamed' in col:
            df.drop(col, axis=1, inplace=True)
    return df
