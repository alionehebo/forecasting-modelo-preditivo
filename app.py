import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

# 1. CONFIGURAÇÃO DA PÁGINA WEB
st.set_page_config(
    page_title="Dashboard CEAPS - Senado Federal",
    page_icon="📊",
    layout="wide"
)

st.title("🏛️ Dashboard de Controle Orçamentário - CEAPS")
st.markdown("Análise de reembolsos de despesas parlamentares e projeções preditivas para suporte à decisão.")

# 2. FUNÇÃO OTIMIZADA PARA CARREGAMENTO DOS DADOS HISTÓRICOS (2022)
@st.cache_data
def carregar_dados_2022():
    # URL oficial dos dados de 2022 no portal do Senado Federal
    url = "https://www.senado.gov.br/transparencia/LAI/verba/despesa_ceaps_2022.csv"
    
    # Leitura aplicando as regras de negócio descobertas no início do projeto
    df = pd.read_csv(url, sep=';', encoding='latin1', skiprows=1)
    
    # Tratamento e conversão de valores monetários
    df['VALOR_REEMBOLSADO'] = (
        df['VALOR_REEMBOLSADO']
        .astype(str)
        .str.replace(',', '.')
        .astype(float)
    )
    
    # Tratamento estrito de datas (dayfirst=True para evitar inversão de mês/dia)
    df['DATA'] = pd.to_datetime(df['DATA'], dayfirst=True, errors='coerce')
    
    # Eliminar registros corrompidos sem data válida
    df = df.dropna(subset=['DATA'])
    return df

# Execução do carregamento com feedback visual
with st.spinner("🔄 Carregando base de dados do Senado..."):
    df_plot = carregar_dados_2022()

# 3. BARRA LATERAL (SIDEBAR) - FILTROS DINÂMICOS
st.sidebar.header("🔍 Painel de Filtros")

# Criando a lista exclusiva de senadores organizados em ordem alfabética
lista_senadores = sorted(df_plot['SENADOR'].dropna().unique())
opcoes_filtro = ["Todos"] + lista_senadores

senador_selecionado = st.sidebar.selectbox(
    "Selecione o Parlamentar:",
    options=opcoes_filtro
)

st.sidebar.markdown("---")
st.sidebar.info(
    "💡 **Dica de Uso:** Alterne entre os parlamentares para filtrar instantaneamente "
    "o ranking de acumulados e a tabela de notas fiscais brutas na aba histórica."
)

# =====================================================================
# 4. CRIAÇÃO DAS ABAS NA INTERFACE GRÁFICA PRINCIPAL
# =====================================================================
aba_historico, aba_previsao = st.tabs([
    "📊 Análise Histórica (2022)", 
    "🔮 Previsão do Orçamento (Avançado)"
])

# ---------------------------------------------------------------------
# ABA 1: ANÁLISE HISTÓRICA (Acomoda os gráficos de 2022)
# ---------------------------------------------------------------------
with aba_historico:
    st.subheader("Análise de Despesas Executadas no Ano de 2022")
    
    # Divisão em duas colunas simétricas para o layout corporativo
    col1, col2 = st.columns(2)
    
    # --- COLUNA 1: Gráfico de Barras (Visão Agregada do Acumulado) ---
    with col1:
        st.markdown("### 🏆 Maiores Gastos Acumulados")
        
        # Aplicação da regra de negócio de agrupamento conforme o filtro selecionado
        if senador_selecionado == "Todos":
            st.write("Exibindo o Top 10 senadores que mais geraram custos no ano:")
            df_gasto_senador = (
                df_plot.groupby('SENADOR')['VALOR_REEMBOLSADO']
                .sum()
                .reset_index()
                .sort_values(by='VALOR_REEMBOLSADO', ascending=False)
                .head(10)
            )
        else:
            st.write(f"Gasto acumulado total do parlamentar selecionado:")
            df_gasto_senador = (
                df_plot[df_plot['SENADOR'] == senador_selecionado]
                .groupby('SENADOR')['VALOR_REEMBOLSADO']
                .sum()
                .reset_index()
            )
            
        # Plotagem isolada e segura usando plt.subplots() para evitar sobreposição de memória
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(
            data=df_gasto_senador, 
            x='VALOR_REEMBOLSADO', 
            y='SENADOR', 
            ax=ax, 
            palette='Blues_r'
        )
        ax.set_xlabel("Total Reembolsado (R$)")
        ax.set_ylabel("Senador")
        plt.tight_layout()
        st.pyplot(fig)

    # --- COLUNA 2: Dados Brutos (Visão Unitária das Notas Fiscais) ---
    with col2:
        st.markdown("### 📄 Visualização das Notas Fiscais Brutas")
        
        if senador_selecionado == "Todos":
            st.write("Exibindo os 100 maiores reembolsos individuais (Eventos Isolados):")
            dados_exibicao = df_plot.sort_values(by='VALOR_REEMBOLSADO', ascending=False).head(100)
        else:
            st.write(f"Notas fiscais registradas para: {senador_selecionado}")
            dados_exibicao = df_plot[df_plot['SENADOR'] == senador_selecionado].sort_values(by='VALOR_REEMBOLSADO', ascending=False)

        # Seleção estrita de colunas para otimização de espaço na tela
        colunas_visiveis = ['SENADOR', 'DATA', 'TIPO_DESPESA', 'VALOR_REEMBOLSADO', 'FORNECEDOR']
        
        # Renderização da tabela interativa ocupando a largura total do container
        st.dataframe(dados_exibicao[colunas_visiveis], use_container_width=True)


# ---------------------------------------------------------------------
# ABA 2: PREVISÃO DO ORÇAMENTO (MACHINE LEARNING)
# ---------------------------------------------------------------------
with aba_previsao:
    st.header("🔮 Projeção Estatística de Demandas Orçamentárias")
    st.markdown(
        "Esta seção utiliza o algoritmo de inteligência artificial **Facebook Prophet** "
        "para analisar os padrões de sazonalidade e antecipar o volume diário de gastos "
        "para os próximos 90 dias."
    )

    try:
        # 1. Carregamento seguro do binário congelado da IA (.pkl)
        with open('modelo_prophet.pkl', 'rb') as f:
            model_carregado = pickle.load(f)

        # 2. Geração da linha do tempo futura e execução rápida das inferências
        future = model_carregado.make_future_dataframe(periods=90)
        forecast = model_carregado.predict(future)
        
        # Regra de negócio matemática obrigatória: Eliminar distorções de valores negativos nos finais de semana
        forecast['yhat'] = forecast['yhat'].clip(lower=0)
        forecast['yhat_lower'] = forecast['yhat_lower'].clip(lower=0)
        forecast['yhat_upper'] = forecast['yhat_upper'].clip(lower=0)

        # 3. Renderização do Gráfico Nativo de Tendência do Prophet
        st.subheader("📈 Linha de Tendência e Margens de Confiança")
        fig_prophet = model_carregado.plot(forecast)
        
        # Customização estética dos eixos para clareza executiva
        plt.xlabel("Data da Projeção")
        plt.ylabel("Estimativa Diária de Reembolsos (R$)")
        st.pyplot(fig_prophet)

        # 4. Painel Executivo de Suporte à Tomada de Decisão Financeira
        st.subheader("📋 Planilha de Prospecção de Gastos (Próximas Semanas)")
        
        # Filtro cronológico para exibir estritamente as previsões de datas futuras no dashboard
        data_corte_futuro = '2023-01-31'
        futuro_filtrado = forecast[forecast['ds'] > data_corte_futuro][['ds', 'yhat', 'yhat_lower', 'yhat_upper']].head(15)
        
        # Renomeação formal das colunas para apresentação à liderança
        futuro_filtrado.columns = ['Data Prevista', 'Previsão Alvo (R$)', 'Cenário Mínimo (R$)', 'Cenário Máximo (R$)']
        
        # Estilização profissional aplicando formatação monetária (R$) brasileira nas colunas flutuantes
        st.dataframe(futuro_filtrado.style.format({
            'Previsão Alvo (R$)': 'R$ {:.2f}',
            'Cenário Mínimo (R$)': 'R$ {:.2f}',
            'Cenário Máximo (R$)': 'R$ {:.2f}'
        }), use_container_width=True)

    except FileNotFoundError:
        # Tratamento preventivo de exceção de arquivo ausente
        st.error(
            "⚠️ **Arquivo de IA Ausente:** O arquivo contendo o modelo treinado (`modelo_prophet.pkl`) "
            "não foi localizado na raiz do diretório. Execute o comando `python treinar_modelo.py` no terminal "
            "do VS Code para gerar os pesos binários antes de renderizar esta aba."
        )