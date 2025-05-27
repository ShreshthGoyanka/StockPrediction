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

        if (!stock) {
            $messageArea.text('Please enter a valid stock symbol.').css('color', 'red');
            return;
        }

        if (!isHistoric) {
            const start = $startDate.val();
            const end = $endDate.val();

            if (!start || !end) {
                $messageArea.text('Please select both start and end dates.').css('color', 'red');
                return;
            }

            if (new Date(start) > new Date(end)) {
                $messageArea.text('Start date must be before end date.').css('color', 'red');
                return;
            }
        }

        $messageArea
            .text(`Training initiated for ${stock} ${isHistoric ? 'on full historical data' : `from ${$startDate.val()} to ${$endDate.val()}`}.`)
            .css('color', 'green');
    });

    $toggleTheme.click(function () {
        $body.toggleClass('light-theme dark-theme');
        const isDark = $body.hasClass('dark-theme');
        $themeIcon.removeClass('fa-sun fa-moon').addClass(isDark ? 'fa-sun' : 'fa-moon');
        // Save theme to localStorage
        localStorage.setItem('theme', isDark ? 'dark' : 'light');
    });
});