document.addEventListener('DOMContentLoaded', () => {
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const previewArea = document.getElementById('previewArea');
    const tabsContainer = document.getElementById('tabsContainer');
    const dataContainer = document.getElementById('dataContainer');
    const badges = document.querySelectorAll('.badge');

    let datasets = {};

    // --- Drag and Drop Handling ---
    dropzone.addEventListener('click', () => fileInput.click());

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });

    fileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
    });

    // --- File Processing ---
    async function handleFiles(files) {
        if (!files || files.length === 0) return;

        datasets = {}; // Reset
        let filesProcessed = 0;

        for (let i = 0; i < files.length; i++) {
            const file = files[i];
            const fileName = file.name.toLowerCase();

            // Highlight badges
            badges.forEach(badge => {
                if(fileName.includes(badge.textContent.toLowerCase())) {
                    badge.classList.add('active');
                }
            });

            if (fileName.endsWith('.json')) {
                await processJSON(file, fileName);
                filesProcessed++;
            } else if (fileName.endsWith('.csv')) {
                await processCSV(file, fileName);
                filesProcessed++;
            }
        }

        if (Object.keys(datasets).length > 0) {
            setupPreview();
        }
    }

    function processJSON(file, name) {
        return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onload = (e) => {
                try {
                    const data = JSON.parse(e.target.result);
                    datasets[name] = data;
                    resolve();
                } catch(err) {
                    console.error("Invalid JSON in " + name, err);
                    resolve(); // gracefully fail single file
                }
            };
            reader.readAsText(file);
        });
    }

    function processCSV(file, name) {
        return new Promise((resolve, reject) => {
            Papa.parse(file, {
                header: true,
                dynamicTyping: true,
                skipEmptyLines: true,
                complete: function(results) {
                    datasets[name] = results.data;
                    resolve();
                },
                error: function(err) {
                    console.error("CSV Parse Error", err);
                    resolve();
                }
            });
        });
    }

    // --- UI Rendering ---
    function setupPreview() {
        previewArea.classList.remove('hidden');
        tabsContainer.innerHTML = '';
        
        const fileNames = Object.keys(datasets).sort();
        
        fileNames.forEach((name, index) => {
            const btn = document.createElement('button');
            btn.className = `tab-btn ${index === 0 ? 'active' : ''}`;
            btn.textContent = name;
            btn.onclick = () => {
                document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                renderData(name);
            };
            tabsContainer.appendChild(btn);

            if (index === 0) {
                renderData(name);
            }
        });
    }

    function renderData(fileName) {
        const data = datasets[fileName];
        dataContainer.innerHTML = ''; // clear

        if (!data || data.length === 0) {
            dataContainer.innerHTML = '<div class="empty-state">No data available</div>';
            return;
        }

        const wrapper = document.createElement('div');
        wrapper.className = 'table-wrapper';

        const table = document.createElement('table');
        const thead = document.createElement('thead');
        const tbody = document.createElement('tbody');

        // Extract headers from first object. 
        // Note: For complex nested JSON like users.json, we might want to flatten or stringify.
        let firstItem = data[0];
        if (typeof firstItem !== 'object' || firstItem === null) {
             dataContainer.innerHTML = '<div class="empty-state">Data format not supported for table view</div>';
             return;
        }

        const headers = Object.keys(firstItem);
        
        // Header Row
        const trHead = document.createElement('tr');
        headers.forEach(h => {
            const th = document.createElement('th');
            th.textContent = h;
            trHead.appendChild(th);
        });
        thead.appendChild(trHead);

        // Data Rows (limit to 100 for performance on UI)
        const displayLimit = Math.min(data.length, 100);
        for(let i=0; i < displayLimit; i++){
            const rowItem = data[i];
            const tr = document.createElement('tr');
            
            headers.forEach(h => {
                const td = document.createElement('td');
                let cellData = rowItem[h];
                
                // Handle nested objects
                if (typeof cellData === 'object' && cellData !== null) {
                    cellData = JSON.stringify(cellData);
                }
                
                td.textContent = cellData !== undefined && cellData !== null ? cellData : '-';
                td.title = cellData; // tooltip for truncated text
                tr.appendChild(td);
            });
            tbody.appendChild(tr);
        }

        table.appendChild(thead);
        table.appendChild(tbody);
        wrapper.appendChild(table);
        dataContainer.appendChild(wrapper);

        // Add a note if data is truncated
        if(data.length > displayLimit) {
            const note = document.createElement('div');
            note.style.padding = '12px 20px';
            note.style.fontSize = '0.85rem';
            note.style.color = 'var(--text-secondary)';
            note.style.background = 'rgba(0,0,0,0.2)';
            note.textContent = `Showing 100 of ${data.length} records.`;
            dataContainer.appendChild(note);
        }
    }
});
