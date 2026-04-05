// Global variables
let trendChart, distributionChart, confidenceChart;
let metricsUpdateInterval;

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    initializeCharts();
    loadMetrics();
    loadRecentTransactions();
    setupEventListeners();
    
    // Initial chart update
    setTimeout(() => {
        updateCharts();
    }, 1000);
    
    // Auto-refresh every 5 seconds
    metricsUpdateInterval = setInterval(() => {
        loadMetrics();
        loadRecentTransactions();
        updateCharts();
    }, 5000);
    
    // Smooth scrolling for navigation
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                
                // Update active nav link
                document.querySelectorAll('.nav-link').forEach(link => {
                    link.classList.remove('active');
                });
                this.classList.add('active');
            }
        });
    });
});

// Setup event listeners
function setupEventListeners() {
    // Transaction form submission
    const form = document.getElementById('transactionForm');
    if (form) {
        form.addEventListener('submit', handleTransactionSubmit);
    }
    
    // Threshold slider
    const slider = document.getElementById('thresholdSlider');
    if (slider) {
        slider.addEventListener('input', function() {
            document.getElementById('thresholdDisplay').textContent = parseFloat(this.value).toFixed(3);
        });
        
        slider.addEventListener('change', function() {
            updateThreshold(parseFloat(this.value));
        });
    }
}

// Handle transaction form submission
async function handleTransactionSubmit(e) {
    e.preventDefault();
    
    const formData = {
        amount: parseFloat(document.getElementById('amount').value),
        type: document.getElementById('type').value,
        oldBalanceOrig: parseFloat(document.getElementById('oldBalanceOrig').value),
        newBalanceOrig: parseFloat(document.getElementById('newBalanceOrig').value),
        oldBalanceDest: parseFloat(document.getElementById('oldBalanceDest').value) || 0,
        newBalanceDest: parseFloat(document.getElementById('newBalanceDest').value) || 0
    };
    
    try {
        const response = await fetch('/api/submit_transaction', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResult(data);
            loadMetrics();
            loadRecentTransactions();
            e.target.reset();
        } else {
            alert('Error: ' + data.error);
        }
    } catch (error) {
        console.error('Error submitting transaction:', error);
        alert('Failed to submit transaction. Please try again.');
    }
}

// Display transaction result
function displayResult(data) {
    const resultPanel = document.getElementById('resultPanel');
    const resultContent = document.getElementById('resultContent');
    
    const statusClass = data.is_fraud ? 'result-fraud' : 'result-legitimate';
    const statusIcon = data.is_fraud ? 'fa-exclamation-triangle' : 'fa-check-circle';
    const statusText = data.is_fraud ? 'FRAUD DETECTED' : 'LEGITIMATE TRANSACTION';
    const statusColor = data.is_fraud ? '#f5576c' : '#43e97b';
    
    resultContent.innerHTML = `
        <div class="${statusClass}">
            <i class="fas ${statusIcon}"></i>
            <h3 style="color: ${statusColor}; margin-bottom: 1rem;">${statusText}</h3>
            <div class="result-details">
                <div class="result-detail">
                    <div class="result-detail-label">Transaction ID</div>
                    <div class="result-detail-value">#${data.transaction_id}</div>
                </div>
                <div class="result-detail">
                    <div class="result-detail-label">Confidence Score</div>
                    <div class="result-detail-value">${(data.confidence * 100).toFixed(1)}%</div>
                </div>
                <div class="result-detail">
                    <div class="result-detail-label">Threshold Used</div>
                    <div class="result-detail-value">${(data.threshold * 100).toFixed(1)}%</div>
                </div>
                <div class="result-detail">
                    <div class="result-detail-label">Status</div>
                    <div class="result-detail-value">${data.status}</div>
                </div>
            </div>
        </div>
    `;
    
    resultPanel.style.display = 'block';
    resultPanel.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

// Close result panel
function closeResult() {
    document.getElementById('resultPanel').style.display = 'none';
}

// Load system metrics
async function loadMetrics() {
    try {
        const response = await fetch('/api/metrics');
        const data = await response.json();
        
        if (data.success) {
            document.getElementById('totalTransactions').textContent = data.total_transactions.toLocaleString();
            document.getElementById('flaggedTransactions').textContent = data.flagged_transactions.toLocaleString();
            document.getElementById('fraudRate').textContent = data.fraud_rate.toFixed(2) + '%';
            document.getElementById('currentThreshold').textContent = data.current_threshold.toFixed(3);
            document.getElementById('f1Score').textContent = data.f1_score.toFixed(3);
            
            // Update performance bars
            updatePerformanceBar('precisionBar', 'precisionValue', data.precision);
            updatePerformanceBar('recallBar', 'recallValue', data.recall);
            updatePerformanceBar('f1Bar', 'f1ValueDetailed', data.f1_score);
            
            // Update threshold display
            document.getElementById('thresholdDisplay').textContent = data.current_threshold.toFixed(3);
            document.getElementById('thresholdSlider').value = data.current_threshold;
        }
    } catch (error) {
        console.error('Error loading metrics:', error);
    }
}

// Update performance bar
function updatePerformanceBar(barId, valueId, value) {
    const bar = document.getElementById(barId);
    const valueElement = document.getElementById(valueId);
    
    if (bar && valueElement) {
        bar.style.width = (value * 100) + '%';
        valueElement.textContent = value.toFixed(3);
    }
}

// Load recent transactions
async function loadRecentTransactions() {
    try {
        const response = await fetch('/api/recent_transactions?limit=20');
        const data = await response.json();
        
        if (data.success) {
            const listContainer = document.getElementById('transactionsList');
            
            if (data.transactions.length === 0) {
                listContainer.innerHTML = `
                    <div class="empty-state">
                        <i class="fas fa-inbox"></i>
                        <p>No transactions yet</p>
                    </div>
                `;
            } else {
                listContainer.innerHTML = data.transactions.map(t => {
                    return `
                    <div class="transaction-item">
                        <div class="transaction-header">
                            <span class="transaction-id">Transaction #${t.id}</span>
                            <span class="transaction-badge ${t.is_fraud ? 'badge-fraud' : 'badge-legitimate'}">
                                ${t.status}
                            </span>
                        </div>
                        <div class="transaction-details">
                            <div class="transaction-detail">
                                <span>Amount:</span>
                                <strong>$${parseFloat(t.amount).toLocaleString()}</strong>
                            </div>
                            <div class="transaction-detail">
                                <span>Type:</span>
                                <strong>${t.type}</strong>
                            </div>
                            <div class="transaction-detail">
                                <span>Confidence:</span>
                                <strong>${(t.confidence * 100).toFixed(1)}%</strong>
                            </div>
                        </div>
                        <div style="margin-top: 0.5rem; font-size: 0.75rem; color: var(--text-secondary);">
                            ${new Date(t.timestamp).toLocaleString()}
                        </div>
                    </div>
                `;
                }).join('');
            }
        }
    } catch (error) {
        console.error('Error loading transactions:', error);
    }
}

// Update threshold
async function updateThreshold(value) {
    try {
        const response = await fetch('/api/update_threshold', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ threshold: value })
        });
        
        const data = await response.json();
        
        if (data.success) {
            console.log('Threshold updated successfully');
            loadMetrics();
        } else {
            alert('Error updating threshold: ' + data.error);
        }
    } catch (error) {
        console.error('Error updating threshold:', error);
    }
}

// Reset threshold
function resetThreshold() {
    document.getElementById('thresholdSlider').value = 0.5;
    document.getElementById('thresholdDisplay').textContent = '0.500';
    updateThreshold(0.5);
}

// Refresh transactions
function refreshTransactions() {
    loadRecentTransactions();
    
    // Visual feedback
    const btn = event.target.closest('button');
    const icon = btn.querySelector('i');
    icon.classList.add('fa-spin');
    
    setTimeout(() => {
        icon.classList.remove('fa-spin');
    }, 1000);
}

// Initialize charts
function initializeCharts() {
    const chartOptions = {
        responsive: true,
        maintainAspectRatio: true,
        plugins: {
            legend: {
                labels: {
                    color: '#a8a8b3',
                    font: {
                        family: 'Inter'
                    }
                }
            }
        },
        scales: {
            y: {
                ticks: { color: '#a8a8b3' },
                grid: { color: 'rgba(168, 168, 179, 0.1)' }
            },
            x: {
                ticks: { color: '#a8a8b3' },
                grid: { color: 'rgba(168, 168, 179, 0.1)' }
            }
        }
    };
    
    // Trend Chart
    const trendCtx = document.getElementById('trendChart');
    if (trendCtx) {
        trendChart = new Chart(trendCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [{
                    label: 'Legitimate',
                    data: [],
                    borderColor: '#43e97b',
                    backgroundColor: 'rgba(67, 233, 123, 0.1)',
                    tension: 0.4,
                    fill: true
                }, {
                    label: 'Fraud',
                    data: [],
                    borderColor: '#f5576c',
                    backgroundColor: 'rgba(245, 87, 108, 0.1)',
                    tension: 0.4,
                    fill: true
                }]
            },
            options: chartOptions
        });
    }
    
    // Distribution Chart
    const distCtx = document.getElementById('distributionChart');
    if (distCtx) {
        distributionChart = new Chart(distCtx, {
            type: 'doughnut',
            data: {
                labels: ['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'],
                datasets: [{
                    data: [0, 0, 0, 0, 0],
                    backgroundColor: [
                        '#667eea',
                        '#764ba2',
                        '#f093fb',
                        '#4facfe',
                        '#43e97b'
                    ]
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            color: '#a8a8b3',
                            font: { family: 'Inter' }
                        }
                    }
                }
            }
        });
    }
    
    // Confidence Chart
    const confCtx = document.getElementById('confidenceChart');
    if (confCtx) {
        confidenceChart = new Chart(confCtx, {
            type: 'bar',
            data: {
                labels: ['0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0'],
                datasets: [{
                    label: 'Transaction Count',
                    data: [0, 0, 0, 0, 0],
                    backgroundColor: 'rgba(102, 126, 234, 0.6)',
                    borderColor: '#667eea',
                    borderWidth: 2
                }]
            },
            options: {
                ...chartOptions,
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { color: '#a8a8b3' },
                        grid: { color: 'rgba(168, 168, 179, 0.1)' }
                    },
                    x: {
                        ticks: { color: '#a8a8b3' },
                        grid: { color: 'rgba(168, 168, 179, 0.1)' }
                    }
                }
            }
        });
    }
}

// Update charts with new data
async function updateCharts() {
    try {
        // Update trend chart
        const historyResponse = await fetch('/api/transaction_history');
        const historyData = await historyResponse.json();
        
        if (historyData.success && trendChart) {
            trendChart.data.labels = historyData.timestamps.slice(-20);
            trendChart.data.datasets[0].data = historyData.legitimate_counts.slice(-20);
            trendChart.data.datasets[1].data = historyData.fraud_counts.slice(-20);
            trendChart.update('none');
        }
        
        // Update distribution and confidence charts with recent transactions
        const transResponse = await fetch('/api/recent_transactions?limit=100');
        const transData = await transResponse.json();
        
        if (transData.success && transData.transactions.length > 0) {
            // Update distribution chart
            if (distributionChart) {
                const typeCounts = {
                    'PAYMENT': 0,
                    'TRANSFER': 0,
                    'CASH_OUT': 0,
                    'DEBIT': 0,
                    'CASH_IN': 0
                };
                
                transData.transactions.forEach(t => {
                    if (typeCounts.hasOwnProperty(t.type)) {
                        typeCounts[t.type]++;
                    }
                });
                
                distributionChart.data.datasets[0].data = [
                    typeCounts.PAYMENT,
                    typeCounts.TRANSFER,
                    typeCounts.CASH_OUT,
                    typeCounts.DEBIT,
                    typeCounts.CASH_IN
                ];
                distributionChart.update('none');
            }
            
            // Update confidence chart
            if (confidenceChart) {
                const confidenceBins = [0, 0, 0, 0, 0];
                
                transData.transactions.forEach(t => {
                    const conf = t.confidence;
                    if (conf < 0.2) confidenceBins[0]++;
                    else if (conf < 0.4) confidenceBins[1]++;
                    else if (conf < 0.6) confidenceBins[2]++;
                    else if (conf < 0.8) confidenceBins[3]++;
                    else confidenceBins[4]++;
                });
                
                confidenceChart.data.datasets[0].data = confidenceBins;
                confidenceChart.update('none');
            }
        }
    } catch (error) {
        console.error('Error updating charts:', error);
    }
}

// Keyboard shortcuts
document.addEventListener('keydown', function(e) {
    // Ctrl/Cmd + K to focus on transaction amount
    if ((e.ctrlKey || e.metaKey) && e.key === 'k') {
        e.preventDefault();
        document.getElementById('amount').focus();
    }
    
    // Ctrl/Cmd + R to refresh transactions
    if ((e.ctrlKey || e.metaKey) && e.key === 'r') {
        e.preventDefault();
        refreshTransactions();
    }
});

// Cleanup on page unload
window.addEventListener('beforeunload', function() {
    if (metricsUpdateInterval) {
        clearInterval(metricsUpdateInterval);
    }
});

// Add animation on scroll
const observerOptions = {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
};

const observer = new IntersectionObserver(function(entries) {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.style.opacity = '1';
            entry.target.style.transform = 'translateY(0)';
        }
    });
}, observerOptions);

// Observe all sections
document.querySelectorAll('section').forEach(section => {
    section.style.opacity = '0';
    section.style.transform = 'translateY(20px)';
    section.style.transition = 'opacity 0.6s ease, transform 0.6s ease';
    observer.observe(section);
});

console.log('🚀 FraudShield AI Initialized Successfully');
console.log('📊 Real-time monitoring active');
console.log('🤖 DQN Model: Ready');
