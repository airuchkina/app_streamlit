import numpy as np
import pandas as pd
import re

def fix_torque(df):
    for col in ['mileage', 'engine', 'max_power']:
    # оставляем только цифры
        df[col] = df[col].astype(str).str.extract(r'(\d+\.?\d*)').astype(float)

    # создам  будущие колонки
    df['torque_num'] = np.nan
    df['max_torque_rpm'] = np.nan
    # Привожу к строке + нижний регистр (убрать Nm)  + убрать запятые  (4,500 -> 4500)
    temp = df['torque'].astype(str).str.lower().str.replace(',', '')
    # Извлекаем значение момента (первое число в строке)
    # df['torque_num'] = t.str.extract(r'(\d+\.?\d*)').astype(float)
    
    # Извлекаем все числа из строк в виде списков
    all_numbers = temp.apply(lambda x: re.findall(r'\d+\.?\d*', str(x)))
    # Распределяем найденные числа по колонкам
    for i in range(len(all_numbers)):
        current_list = all_numbers.iloc[i]  #список чисел для текущей строки
        text = temp.iloc[i]               # исходный текст этой строки
        
        # В строке два числа и более (те есть и момент и обороты)
        if len(current_list) >= 2:
            # Первое число - момент (пишу в torque_num)
            df.at[df.index[i], 'torque_num'] = float(current_list[0])
            # Последнее число - обороты (RPM) Это оработает ситуацию 1750-2750rpm
            df.at[df.index[i], 'max_torque_rpm'] = float(current_list[-1])
            
        # В строке всего одно число
        elif len(current_list) == 1:
            val = current_list[0]
            # если перед числом стоят маркеры оборотов @, at, rpm, ~, / - которые я взяла выше из анализа единиц измерения,
            # то записываем число в колонку max_torque_rpm
            # escape - чтобы точка в числе не воспринималась регуляркой как спецсимвол
            if re.search(r'(@|at|~|/)\s*' + re.escape(val), text):
                df.at[df.index[i], 'max_torque_rpm'] = float(val)
            else:
                # Если маркеров нет, считаем это число моментом
                df.at[df.index[i], 'torque_num'] = float(val)

    # Обработка единиц измерения
    # ищем 'kgm' в тексте и перевожу в mn 
    is_kgm = temp.str.contains('kgm', na=False)
    df['torque'] = np.where(is_kgm, df['torque_num'] * 9.80665, df['torque_num'])

    df.drop(columns=['torque_num'], inplace=True)
    return df


def nan_create(df):
    cols = ['mileage', 'engine', 'max_power', 'torque', 'seats', 'max_torque_rpm']

    train_medians = df[cols].median()

    df[cols] = df[cols].fillna(train_medians)
    return df
    # df = df.drop_duplicates(subset=df.columns.drop('selling_price'), keep='first')
    # # обновляю индексы
    # df = df.reset_index(drop=True)
