$(document).ready(function () {
    const $historic = $('#historic');
    const $startDate = $('#startDate');
    const $endDate = $('#endDate');
    const $messageArea = $('#messageArea');
    const $toggleTheme = $('#toggleTheme');
    const $themeIcon = $('#themeIcon');
    const $body = $('body');

    // Load theme from localStorage
    const savedTheme = localStorage.getItem('theme');
    if (savedTheme === 'dark') {
        $body.removeClass('light-theme').addClass('dark-theme');
        $themeIcon.removeClass('fa-moon').addClass('fa-sun');
    } else {
        $body.removeClass('dark-theme').addClass('light-theme');
        $themeIcon.removeClass('fa-sun').addClass('fa-moon');
    }

    function toggleDateInputs() {
        const isChecked = $historic.is(':checked');
        $startDate.prop('disabled', isChecked);
        $endDate.prop('disabled', isChecked);
        if (isChecked) {
            $startDate.val('').addClass('blurred');
            $endDate.val('').addClass('blurred');
        } else {
            const today = new Date().toISOString().split('T')[0];
            $startDate.attr('max', today).removeClass('blurred');
            $endDate.attr('max', today).removeClass('blurred');
        }
    }

    $historic.on('change', toggleDateInputs);
    toggleDateInputs();

    $('#submitBtn').click(function () {
        const stock = $('#stockName').val().trim();
        const isHistoric = $historic.is(':checked');
        const start = $startDate.val();
        const end = $endDate.val();

        if (!stock) {
            $messageArea.text('Please enter a valid stock symbol.').css('color', 'red');
            return;
        }
        if (!isHistoric) {
            if (!start || !end) {
                $messageArea.text('Please select both start and end dates.').css('color', 'red');
                return;
            }
            if (new Date(start) > new Date(end)) {
                $messageArea.text('Start date must be before end date.').css('color', 'red');
                return;
            }
        }

        $messageArea.text('Processing...').css('color', 'blue');

        // Send data to Flask backend
        $.ajax({
            url: 'http://127.0.0.1:5000/analyze',
            method: 'POST',
            contentType: 'application/json',
            data: JSON.stringify({
                stock: stock,
                start_date: start,
                end_date: end,
                historic: isHistoric
            }),
            success: function (response) {
                // Show insights and recommendations
                let html = `<b>Analysis Complete!</b><br>`;
                html += `<b>Insights:</b><ul>`;
                response.insights.forEach(i => html += `<li>${i}</li>`);
                html += `</ul><b>Recommendations:</b><ul>`;
                response.recommendations.forEach(r => html += `<li>${r}</li>`);
                html += `</ul>`;
                $messageArea.html(html).css('color', 'green');
            },
            error: function () {
                $messageArea.text('Error processing request.').css('color', 'red');
            }
        });
    });

    $toggleTheme.click(function () {
        $body.toggleClass('light-theme dark-theme');
        const isDark = $body.hasClass('dark-theme');
        $themeIcon.removeClass('fa-sun fa-moon').addClass(isDark ? 'fa-sun' : 'fa-moon');
        // Save theme to localStorage
        localStorage.setItem('theme', isDark ? 'dark' : 'light');
    });
});