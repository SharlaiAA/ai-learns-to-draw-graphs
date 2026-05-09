import React, { useState } from 'react';
import './App.css';

function App() {
    const [func, setFunc] = useState('sin(x)');
    const [numNeurons, setNumNeurons] = useState(10);
    const [numEpochs, setNumEpochs] = useState(100);
    const [learningRate, setLearningRate] = useState(0.01);
    const [loading, setLoading] = useState(false);
    const [imageUrl, setImageUrl] = useState(null);
    const [error, setError] = useState(null);

    const handleSubmit = async (e) => {
        e.preventDefault();
        setLoading(true);
        setError(null);
        setImageUrl(null);

        try {
            const url = `http://localhost:5000/${func}/${numNeurons}/${numEpochs}/${learningRate}`;
            console.log('Запрос к:', url);
            
            const response = await fetch(url);
            
            if (!response.ok) {
                throw new Error(`HTTP ошибка! статус: ${response.status}`);
            }
            
            const blob = await response.blob();
            const objectUrl = URL.createObjectURL(blob);
            setImageUrl(objectUrl);
        } catch (err) {
            setError(err.message);
            console.error('Ошибка:', err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="app">
            <header className="header">
                <h1>Нейронная сеть — визуализация обучения</h1>
                <p>Настройте параметры и получите график обучения сети</p>
            </header>

            <div className="container">
                <form onSubmit={handleSubmit} className="form">
                  
                    <div className="form-group">
                        <label htmlFor="func">Аппроксимируемая функция</label>
                        <input
                            type="text"
                            id="fun "
                            value={func}
                            onChange={(e) => setFunc(e.target.value || 'sin(x)')}
                            required
                        />
                        <small>Например, синус, косинус или параболу</small>
                    </div>


                    <div className="form-group">
                        <label htmlFor="numNeurons">Количество нейронов в скрытом слое</label>
                        <input
                            type="number"
                            id="numNeurons"
                            value={numNeurons}
                            onChange={(e) => setNumNeurons(parseInt(e.target.value) || 0)}
                            min={1}
                            max={1000}
                            required
                        />
                        <small>Рекомендуемый диапазон: 5–100</small>
                    </div>

                    <div className="form-group">
                        <label htmlFor="numEpochs">Количество эпох обучения</label>
                        <input
                            type="number"
                            id="numEpochs"
                            value={numEpochs}
                            onChange={(e) => setNumEpochs(parseInt(e.target.value) || 0)}
                            min={1}
                            max={10000}
                            required
                        />
                        <small>Рекомендуемый диапазон: 10–1000</small>
                    </div>

                    <div className="form-group">
                        <label htmlFor="learningRate">Скорость обучения (learning rate)</label>
                        <input
                            type="number"
                            id="learningRate"
                            value={learningRate}
                            onChange={(e) => setLearningRate(parseFloat(e.target.value) || 0)}
                            required
                        />
                        <small>Рекомендуемый диапазон: 0.001–0.1</small>
                    </div>

                    <button type="submit" disabled={loading} className="submit-btn">
                        {loading ? 'Обучение...' : 'Запустить обучение'}
                    </button>
                </form>

                <div className="result">
                    {loading && (
                        <div className="loading">
                            <div className="spinner"></div>
                            <p>Обучение нейронной сети. Пожалуйста, подождите...</p>
                        </div>
                    )}

                    {error && (
                        <div className="error">
                            <h3>Ошибка:</h3>
                            <p>{error}</p>
                            <p>Убедитесь, что сервер запущен на порту 5000</p>
                        </div>
                    )}

                    {imageUrl && !loading && (
                        <div className="image-container">
                            <h3>График обучения</h3>
                            <img src={imageUrl} alt="График обучения нейронной сети" />
                            <button 
                                onClick={() => {
                                    const link = document.createElement('a');
                                    link.href = imageUrl;
                                    link.download = 'training_plot.png';
                                    link.click();
                                }}
                                className="download-btn"
                            >
                                Скачать график
                            </button>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}

export default App;