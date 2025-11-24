document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const chatHistory = document.getElementById('chat-history');
    const sendBtn = document.getElementById('send-btn');

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const query = userInput.value.trim();
        
        if (!query) return;

        // Add user message
        appendMessage(query, 'user');
        userInput.value = '';
        userInput.disabled = true;
        sendBtn.disabled = true;

        // Add loading indicator
        const loadingId = appendLoading();

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ query: query })
            });

            if (!response.ok) {
                throw new Error('Network response was not ok');
            }

            const data = await response.json();
            
            // Remove loading
            removeMessage(loadingId);
            
            // Add bot message
            appendMessage(data.answer, 'bot');

        } catch (error) {
            console.error('Error:', error);
            removeMessage(loadingId);
            appendMessage('Sorry, something went wrong. Please try again.', 'bot');
        } finally {
            userInput.disabled = false;
            sendBtn.disabled = false;
            userInput.focus();
        }
    });

    function appendMessage(text, sender) {
        const msgDiv = document.createElement('div');
        msgDiv.className = `message ${sender}-message`;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        // Handle sources if present (split by "Sources:")
        if (sender === 'bot' && text.includes('Sources:')) {
            const parts = text.split('Sources:');
            const mainText = parts[0].trim();
            const sourcesText = parts[1] ? parts[1].trim() : '';
            
            contentDiv.innerHTML = `<p>${formatText(mainText)}</p>`;
            
            if (sourcesText) {
                const sourcesDiv = document.createElement('div');
                sourcesDiv.className = 'sources';
                sourcesDiv.textContent = `Sources: ${sourcesText}`;
                msgDiv.appendChild(contentDiv);
                msgDiv.appendChild(sourcesDiv);
            } else {
                msgDiv.appendChild(contentDiv);
            }
        } else {
            contentDiv.innerHTML = `<p>${formatText(text)}</p>`;
            msgDiv.appendChild(contentDiv);
        }

        chatHistory.appendChild(msgDiv);
        scrollToBottom();
    }

    function appendLoading() {
        const id = 'loading-' + Date.now();
        const msgDiv = document.createElement('div');
        msgDiv.className = 'message bot-message';
        msgDiv.id = id;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        contentDiv.innerHTML = `
            <div class="typing-indicator">
                <div class="dot"></div>
                <div class="dot"></div>
                <div class="dot"></div>
            </div>
        `;
        
        msgDiv.appendChild(contentDiv);
        chatHistory.appendChild(msgDiv);
        scrollToBottom();
        return id;
    }

    function removeMessage(id) {
        const el = document.getElementById(id);
        if (el) el.remove();
    }

    function scrollToBottom() {
        chatHistory.scrollTop = chatHistory.scrollHeight;
    }

    function formatText(text) {
        // Simple formatting: convert newlines to <br>
        return text.replace(/\n/g, '<br>');
    }
});
