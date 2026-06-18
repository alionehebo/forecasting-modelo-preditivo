import pandas as pd
import pickle
from prophet import Prophet

print("🔄 Iniciando o pipeline de treinamento no VS Code...")

# 1. Buscar os dados (Script Mestre que validamos)
anos = [2019, 2020, 2021, 2022]
dfs = []
for ano in anos:
    url = f"https://www.senado.gov.br/transparencia/LAI/verba/despesa_ceaps_{ano}.csv"
    df_ano = pd.read_csv(url, sep=';', encoding='latin1', skiprows=1)
    dfs.append(df_ano)

df_bruto = pd.concat(dfs, ignore_index=True)

# 2. Limpeza Rápida
df_bruto['VALOR_REEMBOLSADO'] = df_bruto['VALOR_REEMBOLSADO'].astype(str).str.replace(',', '.').astype(float)
df_bruto['DATA'] = pd.to_datetime(df_bruto['DATA'], dayfirst=True, errors='coerce')
df_limpo = df_bruto.dropna(subset=['DATA'])

# 3. Formato Time Series (Filtro que descobrimos no Colab)
df_diario = df_limpo.groupby('DATA')['VALOR_REEMBOLSADO'].sum().reset_index()
df_modelagem = df_diario.rename(columns={'DATA': 'ds', 'VALOR_REEMBOLSADO': 'y'})
df_filtrado = df_modelagem[(df_modelagem['ds'] >= '2019-01-01') & (df_modelagem['ds'] <= '2023-01-31')].sort_values(by='ds')

# 4. Treinar o Prophet
print("🤖 Treinando o Facebook Prophet...")
model = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False)
model.fit(df_filtrado)

# 5. O PULO DO GATO: Salvar o modelo em um arquivo binário (.pkl)
print("💾 Salvando o modelo treinado...")
with open('modelo_prophet.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✨ Sucesso! O arquivo 'modelo_prophet.pkl' foi criado e está pronto para o Streamlit.")