import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
from sklearn.ensemble import RandomForestClassifier
from datetime import datetime

# =============================================================================
# MOBILE-FRIENDLY CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Forex Analyzer AI",
    page_icon="📈",
    layout="wide",  # Keep wide but make it responsive
    initial_sidebar_state="collapsed"  # Collapse sidebar on mobile
)

# =============================================================================
# MOBILE-OPTIMIZED CSS
# =============================================================================
st.markdown("""
<style>
    /* Mobile-first responsive design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 1.8rem !important;
            text-align: center;
            margin-bottom: 1rem;
            padding: 0.5rem;
        }
        
        /* Stack all columns vertically on mobile */
        .row-widget.stColumns {
            flex-direction: column !important;
        }
        .row-widget.stColumns > div {
            width: 100% !important;
            margin-bottom: 1rem;
        }
        
        /* Larger touch targets */
        .stButton button {
            width: 100% !important;
            height: 3rem !important;
            font-size: 1.1rem !important;
            margin: 0.25rem 0 !important;
        }
        
        /* Larger form elements */
        .stTextInput input, .stSelectbox select, .stNumberInput input {
            font-size: 1.1rem !important;
            height: 3rem !important;
        }
        
        /* Mobile-optimized metrics */
        .stMetric {
            padding: 0.5rem !important;
            margin: 0.25rem !important;
        }
        
        /* Better spacing for mobile */
        .element-container {
            margin-bottom: 1rem !important;
        }
        
        /* Mobile-friendly code blocks */
        .stCodeBlock {
            font-size: 0.8rem !important;
            overflow-x: auto !important;
        }
        
        /* Adjust sidebar for mobile */
        .css-1d391kg {
            padding: 1rem 0.5rem !important;
        }
    }
    
    /* General mobile improvements */
    .buy-signal {
        border-left: 5px solid #28a745;
        background-color: rgba(40, 167, 69, 0.1);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    .sell-signal {
        border-left: 5px solid #dc3545;
        background-color: rgba(220, 53, 69, 0.1);
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    
    /* Mobile progress bars */
    .stProgress > div > div > div {
        height: 1rem !important;
    }
    
    /* Mobile-friendly expanders */
    .streamlit-expanderHeader {
        font-size: 1rem !important;
        padding: 0.8rem !important;
    }
    
    /* Better mobile tables */
    .dataframe {
        font-size: 0.8rem !important;
    }
    
    /* Mobile alerts */
    .stAlert {
        padding: 0.8rem !important;
        margin: 0.5rem 0 !important;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# CONFIGURATION
# =============================================================================
API_KEY = "fe6aec0e85244251ab5cb28263f98bd6"
BASE_URL = "https://api.twelvedata.com/time_series"

TIMEFRAME_INTERVALS = {
    "1min": "1min", "5min": "5min", "15min": "15min", 
    "1h": "1hour", "4h": "4hour", "1day": "1day", 
    "1week": "1week", "1month": "1month"
}

RATE_LIMIT_DELAY = 0.5

# =============================================================================
# DATA FETCHER CLASS - Mobile Optimized
# =============================================================================
class ForexDataFetcher:
    def __init__(self):
        self.api_key = API_KEY
        self.base_url = BASE_URL
    
    def fetch_forex_data(self, symbol: str, timeframe: str = "1day"):
        if timeframe not in TIMEFRAME_INTERVALS:
            raise ValueError(f"Unsupported timeframe: {timeframe}")
        
        symbol_td = f"{symbol[:3]}/{symbol[3:]}"
        interval = TIMEFRAME_INTERVALS[timeframe]
        outputsize = self._get_optimal_outputsize(timeframe)
        
        url = f"{self.base_url}?symbol={symbol_td}&interval={interval}&outputsize={outputsize}&apikey={self.api_key}"

        try:
            with st.spinner("📡 Fetching data..."):
                response = requests.get(url, timeout=15)
                data = response.json()
            
            if "values" not in data:
                if "message" in data:
                    raise ValueError(f"API Error: {data['message']}")
                raise ValueError(f"Error fetching data: {data}")

            df = pd.DataFrame(data["values"])
            df = self._process_dataframe(df)
            
            time.sleep(RATE_LIMIT_DELAY)
            return df
            
        except requests.exceptions.RequestException as e:
            raise ValueError(f"Network error: {str(e)}")
    
    def _get_optimal_outputsize(self, timeframe: str) -> int:
        outputsize_map = {
            "1min": 240, "5min": 288, "15min": 192, "1h": 168,  # Reduced for mobile
            "4h": 126, "1day": 100, "1week": 52, "1month": 24   # Reduced for faster loading
        }
        return outputsize_map.get(timeframe, 50)
    
    def _process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns={
            "datetime": "date", "open": "open", "high": "high", 
            "low": "low", "close": "close", "volume": "volume"
        })

        numeric_columns = ["open", "high", "low", "close"]
        for col in numeric_columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        if "volume" in df.columns:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
        else:
            df["volume"] = 0

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date").reset_index(drop=True)
        df = df.dropna(subset=numeric_columns)
        
        return df

# =============================================================================
# AI PREDICTOR CLASS - Mobile Optimized
# =============================================================================
class EnhancedForexPredictor:
    def __init__(self):
        self.model = None
        self.feature_columns = []
        self.is_trained = False
    
    def calculate_confidence_tier(self, confidence):
        if confidence >= 0.7:
            return "high", 1, 50
        elif confidence >= 0.6:
            return "medium", 3, 30
        elif confidence >= 0.5:
            return "low", 5, 20
        else:
            return "very_low", 0, 0
    
    def create_features(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()
        
        # Simplified features for mobile performance
        df['price_range'] = (df['high'] - df['low']) / df['open']
        df['price_change'] = (df['close'] - df['open']) / df['open']
        df['body_size'] = abs(df['close'] - df['open']) / (df['high'] - df['low'])
        
        for window in [3, 5, 8]:
            df[f'sma_{window}'] = df['close'].rolling(window=window, min_periods=1).mean()
            df[f'price_vs_sma{window}'] = df['close'] / df[f'sma_{window}']
        
        df['volatility'] = df['close'].pct_change().rolling(window=5, min_periods=1).std()
        
        if 'volume' in df.columns:
            df['volume_sma'] = df['volume'].rolling(window=5, min_periods=1).mean()
            df['volume_ratio'] = df['volume'] / df['volume_sma']
            df['volume_ratio'] = df['volume_ratio'].replace([np.inf, -np.inf], 1.0)
        
        df = df.fillna(method='bfill').fillna(method='ffill').fillna(0)
        return df
    
    def prepare_target(self, data: pd.DataFrame, prediction_horizon: int = 1) -> pd.Series:
        future_return = (data['close'].shift(-prediction_horizon) - data['close']) / data['close']
        target = (future_return > 0).astype(int)
        target = target.fillna(0)
        return target
    
    def train_model(self, data: pd.DataFrame, timeframe: str = "1day"):
        with st.spinner("🤖 Training AI model..."):
            df_with_features = self.create_features(data)
            target = self.prepare_target(df_with_features, 1)
            
            self.feature_columns = [
                'open', 'high', 'low', 'close', 'price_range', 'price_change', 
                'body_size', 'sma_3', 'sma_5', 'sma_8', 'price_vs_sma3',
                'price_vs_sma5', 'price_vs_sma8', 'volatility'
            ]
            
            if 'volume' in df_with_features.columns:
                self.feature_columns.extend(['volume', 'volume_ratio'])
            
            X = df_with_features[self.feature_columns]
            y = target
            
            valid_indices = ~(X.isna().any(axis=1) | y.isna())
            X_clean = X[valid_indices]
            y_clean = y[valid_indices]
            
            if len(X_clean) < 20:
                raise ValueError("Insufficient data for training")
            
            # Simplified model for mobile
            self.model = RandomForestClassifier(
                n_estimators=50,  # Reduced for mobile performance
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1  # Single job for mobile
            )
            
            split_idx = int(len(X_clean) * 0.8)
            X_train, X_val = X_clean.iloc[:split_idx], X_clean.iloc[split_idx:]
            y_train, y_val = y_clean.iloc[:split_idx], y_clean.iloc[split_idx:]
            
            self.model.fit(X_train, y_train)
            
            self.is_trained = True
            return self.model
    
    def predict_with_confidence(self, latest_data: pd.DataFrame):
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        latest_with_features = self.create_features(latest_data)
        X_new = latest_with_features[self.feature_columns].iloc[-1:]
        
        if X_new.isna().any().any():
            X_new = X_new.fillna(0)
        
        prediction = self.model.predict(X_new)[0]
        probabilities = self.model.predict_proba(X_new)[0]
        confidence = max(probabilities)
        
        return prediction, min(confidence, 0.95), probabilities

# =============================================================================
# TIME-BASED PIP TARGETS & HOLDING PERIODS
# =============================================================================
def get_timeframe_pip_targets(timeframe: str, confidence: float) -> dict:
    """Get pip targets and holding periods based on timeframe"""
    base_targets = {
        "1min": {"pip_target": 5, "hold_period": "15-30 minutes", "description": "Scalping Trade"},
        "5min": {"pip_target": 10, "hold_period": "1-2 hours", "description": "Quick Intraday"},
        "15min": {"pip_target": 15, "hold_period": "4 hours", "description": "Day Trade"},
        "30min": {"pip_target": 25, "hold_period": "8 hours", "description": "Swing Setup"},
        "1h": {"pip_target": 40, "hold_period": "1 day", "description": "Swing Trade"},
        "4h": {"pip_target": 60, "hold_period": "3 days", "description": "Position Trade"},
        "1day": {"pip_target": 100, "hold_period": "1 week", "description": "Position Trade"},
        "1week": {"pip_target": 200, "hold_period": "1 month", "description": "Long-term Trade"},
        "1month": {"pip_target": 300, "hold_period": "3 months", "description": "Investment Trade"}
    }
    
    config = base_targets.get(timeframe, base_targets["1h"])
    adjusted_pips = int(config["pip_target"] * confidence)
    
    return {
        "pip_target": max(5, adjusted_pips),
        "hold_period": config["hold_period"],
        "description": config["description"],
        "stop_loss": max(10, adjusted_pips // 2)
    }

def calculate_tp_sl_levels(current_price: float, direction: int, confidence_tier: str, timeframe: str) -> dict:
    timeframe_config = get_timeframe_pip_targets(timeframe, 0.7)  # Base confidence
    
    if confidence_tier == "high":
        take_profit_pips = timeframe_config["pip_target"]
    elif confidence_tier == "medium":
        take_profit_pips = int(timeframe_config["pip_target"] * 0.8)
    elif confidence_tier == "low":
        take_profit_pips = int(timeframe_config["pip_target"] * 0.6)
    else:
        take_profit_pips = 0
    
    stop_loss_pips = max(10, take_profit_pips // 2)
    pip_value = 0.0001
    
    if direction == 1:
        take_profit_price = current_price + (take_profit_pips * pip_value)
        stop_loss_price = current_price - (stop_loss_pips * pip_value)
    else:
        take_profit_price = current_price - (take_profit_pips * pip_value)
        stop_loss_price = current_price + (stop_loss_pips * pip_value)
    
    return {
        'take_profit': round(take_profit_price, 5),
        'stop_loss': round(stop_loss_price, 5),
        'tp_pips': take_profit_pips,
        'sl_pips': stop_loss_pips,
        'reward_risk_ratio': round(take_profit_pips / stop_loss_pips, 1) if stop_loss_pips > 0 else 0,
        'hold_period': timeframe_config["hold_period"]
    }

# =============================================================================
# MOBILE-OPTIMIZED ANALYSIS FUNCTION
# =============================================================================
def perform_enhanced_analysis(symbol: str, timeframe: str) -> dict:
    """Perform comprehensive market analysis - Mobile Optimized"""
    data_fetcher = ForexDataFetcher()
    predictor = EnhancedForexPredictor()
    
    df = data_fetcher.fetch_forex_data(symbol, timeframe)
    
    if len(df) < 20:
        return {'error': 'Insufficient data for analysis'}
    
    # AI Prediction with confidence
    predictor.train_model(df, timeframe)
    prediction, confidence, probabilities = predictor.predict_with_confidence(df)
    
    # Confidence-based trading logic
    confidence_tier, num_trades, pip_target = predictor.calculate_confidence_tier(confidence)
    
    # Risk Management with timeframe-specific targets
    current_price = df.iloc[-1]['close']
    tp_sl_levels = calculate_tp_sl_levels(current_price, prediction, confidence_tier, timeframe)
    
    # Market Context
    market_session = get_market_session()
    
    # Generate trading signals
    signals = generate_trading_signals(prediction, {}, confidence)
    
    return {
        'success': True,
        'symbol': symbol,
        'timeframe': timeframe,
        'analysis_timestamp': df.iloc[-1]['date'].strftime('%Y-%m-%d %H:%M'),
        
        # AI Prediction
        'prediction': 'BUY' if prediction == 1 else 'SELL',
        'confidence': round(confidence * 100, 1),
        'confidence_tier': confidence_tier,
        'probabilities': {
            'sell': round(probabilities[0] * 100, 1),
            'buy': round(probabilities[1] * 100, 1)
        },
        
        # Trading Plan with timeframe targets
        'trading_plan': {
            'recommended_trades': num_trades,
            'pip_target': pip_target,
            'take_profit': tp_sl_levels['take_profit'],
            'stop_loss': tp_sl_levels['stop_loss'],
            'tp_pips': tp_sl_levels['tp_pips'],
            'sl_pips': tp_sl_levels['sl_pips'],
            'reward_risk_ratio': tp_sl_levels['reward_risk_ratio'],
            'hold_period': tp_sl_levels['hold_period']
        },
        
        # Market Context
        'market_session': market_session,
        'current_price': round(current_price, 5),
        'price_change': f"{(current_price - df.iloc[-2]['close']) / df.iloc[-2]['close'] * 100:.2f}%",
        
        # Trading Signals
        'signals': signals
    }

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================
def get_market_session():
    hour = datetime.utcnow().hour
    if 7 <= hour < 16: return "london"
    elif 13 <= hour < 22: return "new_york" 
    elif 0 <= hour < 9: return "asia"
    else: return "overlap"

def generate_trading_signals(prediction: int, patterns: dict, confidence: float) -> dict:
    signals = []
    if prediction == 1 and confidence > 0.6:
        signals.append("🤖 AI BUY SIGNAL")
    elif prediction == 0 and confidence > 0.6:
        signals.append("🤖 AI SELL SIGNAL")
    
    if confidence >= 0.7:
        recommendation = "HIGH CONFIDENCE - AGGRESSIVE TRADING"
    elif confidence >= 0.6:
        recommendation = "MEDIUM CONFIDENCE - MODERATE TRADING" 
    elif confidence >= 0.5:
        recommendation = "LOW CONFIDENCE - CONSERVATIVE TRADING"
    else:
        recommendation = "LOW CONFIDENCE - AVOID TRADING"
    
    return {
        'active_signals': signals,
        'trading_recommendation': recommendation,
        'signal_strength': 'STRONG' if confidence >= 0.7 else 'MODERATE' if confidence >= 0.6 else 'WEAK'
    }

def calculate_position_size(account_balance: float, risk_per_trade: float, stop_loss_pips: int) -> int:
    risk_amount = account_balance * (risk_per_trade / 100)
    pip_value = 10
    position_size = risk_amount / (stop_loss_pips * pip_value)
    return int(position_size * 1000)

# =============================================================================
# MOBILE-OPTIMIZED DISPLAY FUNCTION
# =============================================================================
def display_analysis_result(result: dict, account_balance: float, risk_per_trade: float):
    """Display the analysis results - Mobile Optimized"""
    
    # Main result box
    signal_class = "buy-signal" if result['prediction'] == 'BUY' else "sell-signal"
    
    with st.container():
        st.markdown(f"""
        <div class="{signal_class}">
            <h3>🎯 {result['symbol']} Analysis ({result['timeframe']})</h3>
            <h4>🤖 AI Recommendation: {result['prediction']}</h4>
            <p>🎯 Confidence: {result['confidence']}% | Tier: {result['confidence_tier'].upper()}</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Key metrics in mobile-friendly grid
    st.subheader("📊 Quick Stats")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Confidence", f"{result['confidence']}%")
    with col2:
        st.metric("Price", f"{result['current_price']}")
    with col3:
        st.metric("Change", f"{result['price_change']}")
    with col4:
        st.metric("Session", f"{result['market_session'].title()}")
    
    # Trading Plan - Mobile Optimized
    st.subheader("💼 Trading Plan")
    
    with st.expander("Trading Details", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.info(f"""
            **Position Sizing**
            - Trades: {result['trading_plan']['recommended_trades']}
            - Pip Target: {result['trading_plan']['pip_target']}
            - R:R Ratio: {result['trading_plan']['reward_risk_ratio']}:1
            - Hold Period: {result['trading_plan']['hold_period']}
            """)
        
        with col2:
            st.info(f"""
            **Entry & Exit**
            - Take Profit: {result['trading_plan']['take_profit']}
            - Stop Loss: {result['trading_plan']['stop_loss']}
            - TP Pips: {result['trading_plan']['tp_pips']}
            - SL Pips: {result['trading_plan']['sl_pips']}
            """)
    
    # Probability Analysis
    st.subheader("📈 Probability Analysis")
    
    buy_prob = result['probabilities']['buy']
    sell_prob = result['probabilities']['sell']
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**BUY: {buy_prob}%**")
        st.progress(buy_prob / 100)
    with col2:
        st.write(f"**SELL: {sell_prob}%**")
        st.progress(sell_prob / 100)
    
    # Trading Signals
    st.subheader("📢 Trading Signals")
    
    for signal in result['signals']['active_signals']:
        if "BUY" in signal:
            st.success(signal)
        elif "SELL" in signal:
            st.error(signal)
        else:
            st.info(signal)
    
    st.info(f"**Recommendation:** {result['signals']['trading_recommendation']}")
    
    # Auto-Trading Setup
    with st.expander("🤖 Auto-Trading Setup"):
        position_size = calculate_position_size(
            account_balance, risk_per_trade, result['trading_plan']['sl_pips']
        )
        
        st.code(f"""
# OANDA API Execution
order = {{
    'instrument': '{result['symbol']}',
    'units': {position_size},
    'type': 'MARKET',
    'takeProfit': {result['trading_plan']['take_profit']},
    'stopLoss': {result['trading_plan']['stop_loss']}
}}
        """, language='python')
    
    # Timeframe Guide
    with st.expander("⏰ Timeframe Trading Guide"):
        st.write("""
        **Trading Strategy by Timeframe:**
        • 1min-5min: Scalping (5-10 pips) - Hold 15min-2hrs
        • 15min: Day Trading (15 pips) - Hold 4 hours  
        • 30min: Swing Setup (25 pips) - Hold 8 hours
        • 1h-4h: Swing Trading (40-60 pips) - Hold 1-3 days
        • 1day+: Position Trading (100+ pips) - Hold 1 week+
        """)
    
    # Disclaimer
    st.warning("""
    **⚠️ EDUCATIONAL PURPOSE ONLY**
    This analysis is for educational and demonstration purposes only. 
    Forex trading involves substantial risk of loss.
    """)

# =============================================================================
# MAIN STREAMLIT APP - MOBILE OPTIMIZED
# =============================================================================
def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 Forex Analyzer AI</h1>', unsafe_allow_html=True)
    
    # Mobile-friendly sidebar toggle
    if st.button("☰ Menu", key="menu_toggle"):
        st.session_state.menu_expanded = not st.session_state.get('menu_expanded', False)
    
    # Sidebar (collapsed by default on mobile)
    if st.session_state.get('menu_expanded', False):
        with st.sidebar:
            st.header("🔧 Analysis Parameters")
            
            symbol = st.text_input(
                "Forex Pair",
                value="EURUSD",
                max_chars=6,
                help="Enter 6-character pair (e.g., EURUSD, GBPUSD, USDJPY)"
            ).upper()
            
            timeframe = st.selectbox(
                "Timeframe",
                options=["1min", "5min", "15min", "30min", "1h", "4h", "1day", "1week", "1month"],
                index=4
            )
            
            st.subheader("Account Settings")
            account_balance = st.number_input("Balance ($)", value=10000, min_value=1000, step=1000)
            risk_per_trade = st.slider("Risk (%)", 0.5, 5.0, 2.0, 0.5)
            
            st.markdown("---")
            st.info("📱 **Mobile Optimized**")
            st.warning("**Educational Purpose Only**")
    else:
        # Main input form when sidebar is collapsed
        with st.form("main_analysis_form"):
            col1, col2, col3 = st.columns([2,2,1])
            
            with col1:
                symbol = st.text_input(
                    "Forex Pair",
                    value="EURUSD",
                    max_chars=6
                ).upper()
            
            with col2:
                timeframe = st.selectbox(
                    "Timeframe",
                    options=["15min", "30min", "1h", "4h", "1day"],
                    index=2
                )
            
            with col3:
                st.write("")  # Spacer
                analyze_clicked = st.form_submit_button(
                    "🚀 Analyze",
                    use_container_width=True
                )
        
        # Quick pairs for mobile
        st.subheader("Quick Pairs")
        quick_col1, quick_col2, quick_col3, quick_col4 = st.columns(4)
        
        with quick_col1:
            if st.button("EUR/USD", use_container_width=True):
                symbol = "EURUSD"
                analyze_clicked = True
        with quick_col2:
            if st.button("GBP/USD", use_container_width=True):
                symbol = "GBPUSD"
                analyze_clicked = True
        with quick_col3:
            if st.button("USD/JPY", use_container_width=True):
                symbol = "USDJPY"
                analyze_clicked = True
        with quick_col4:
            if st.button("AUD/USD", use_container_width=True):
                symbol = "AUDUSD"
                analyze_clicked = True
    
    # Default values if sidebar not expanded
    if 'symbol' not in locals():
        symbol = "EURUSD"
        timeframe = "1h"
        account_balance = 10000
        risk_per_trade = 2.0
    
    # Main analysis
    if st.session_state.get('menu_expanded', False):
        analyze_clicked = st.button("🚀 Analyze Market", type="primary", use_container_width=True)
    
    if analyze_clicked:
        if symbol and len(symbol) == 6:
            with st.spinner("🤖 AI is analyzing market data..."):
                try:
                    result = perform_enhanced_analysis(symbol, timeframe)
                    
                    if 'error' in result:
                        st.error(f"❌ {result['error']}")
                    else:
                        display_analysis_result(result, account_balance, risk_per_trade)
                        
                except Exception as e:
                    st.error(f"❌ Analysis failed: {str(e)}")
        else:
            st.error("⚠️ Please enter a valid 6-character Forex pair")
    
    # Mobile footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666; font-size: 0.8rem;'>"
        "📱 Mobile Optimized • Use landscape for best experience • Educational Purpose Only"
        "</div>", 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()