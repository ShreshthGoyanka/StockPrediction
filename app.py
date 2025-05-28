from flask import Flask, request, jsonify
from flask_cors import CORS
from MLcode import MLTradingSystem, simple_backtest_analysis, generate_comprehensive_report

app = Flask(__name__)
CORS(app)  # Allow requests from your frontend

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    symbol = data.get('stock')
    start_date = data.get('start_date')
    end_date = data.get('end_date')
    use_historic = data.get('historic', False)

    # # If "historic" is checked, use a wide date range
    # if use_historic:
    #     start_date = '2000-01-01'
    #     end_date = '2025-05-01'

    # Run your ML pipeline for the selected stock and dates
    trading_system = MLTradingSystem([symbol], start_date, end_date)
    if use_historic:
        trading_system.fetch_historical_data()
    else:
        trading_system.fetch_data()
    
    X, y, clean_data = trading_system.create_features()
    trading_system.train_models(X, y)
    results = simple_backtest_analysis(trading_system, X, y, clean_data)
    report_gen, final_report = generate_comprehensive_report(trading_system, X, y, clean_data, results)

    # Prepare a summary for the frontend
    response = {
        "insights": final_report['insights'],
        "recommendations": final_report['recommendations'],
        "samples": len(clean_data),
        "features": len(X.columns),
        "symbols": [symbol]
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)