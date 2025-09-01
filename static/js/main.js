// Main JavaScript functionality for the regression app

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    const tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // File upload drag and drop functionality
    const fileInput = document.getElementById('fileInput');
    if (fileInput) {
        const uploadForm = document.getElementById('uploadForm');
        
        uploadForm.addEventListener('dragover', function(e) {
            e.preventDefault();
            uploadForm.classList.add('bg-light');
        });
        
        uploadForm.addEventListener('dragleave', function() {
            uploadForm.classList.remove('bg-light');
        });
        
        uploadForm.addEventListener('drop', function(e) {
            e.preventDefault();
            uploadForm.classList.remove('bg-light');
            
            if (e.dataTransfer.files.length) {
                fileInput.files = e.dataTransfer.files;
            }
        });
    }

    // Form validation
    const forms = document.querySelectorAll('form');
    forms.forEach(form => {
        form.addEventListener('submit', function(e) {
            const requiredInputs = form.querySelectorAll('[required]');
            let isValid = true;
            
            requiredInputs.forEach(input => {
                if (!input.value.trim()) {
                    isValid = false;
                    input.classList.add('is-invalid');
                } else {
                    input.classList.remove('is-invalid');
                }
            });
            
            if (!isValid) {
                e.preventDefault();
                alert('Veuillez remplir tous les champs obligatoires.');
            }
        });
    });

    // Auto-hide alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        setTimeout(() => {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });

    // Smooth scrolling for anchor links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({
                    behavior: 'smooth',
                    block: 'start'
                });
            }
        });
    });

    // Responsive table handling
    const tables = document.querySelectorAll('.table-responsive');
    tables.forEach(table => {
        if (table.offsetWidth < table.scrollWidth) {
            table.classList.add('shadow');
        }
    });
});

// Utility functions
const RegressionApp = {
    // Format numbers with commas
    formatNumber: function(num) {
        return new Intl.NumberFormat('fr-FR').format(num);
    },
    
    // Round to specified decimals
    round: function(value, decimals = 2) {
        return Number(Math.round(value + 'e' + decimals) + 'e-' + decimals);
    },
    
    // Download data as CSV
    downloadCSV: function(data, filename) {
        const blob = new Blob([data], { type: 'text/csv' });
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.setAttribute('hidden', '');
        a.setAttribute('href', url);
        a.setAttribute('download', filename);
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    },
    
    // Show loading spinner
    showLoading: function(element) {
        element.innerHTML = '<div class="text-center"><div class="spinner-border text-primary" role="status"><span class="visually-hidden">Loading...</span></div></div>';
    },
    
    // Hide loading spinner
    hideLoading: function(element, content) {
        element.innerHTML = content;
    }
};

// Error handling
window.addEventListener('error', function(e) {
    console.error('Application error:', e.error);
    // You could add custom error reporting here
});

// Export for global access
window.RegressionApp = RegressionApp;