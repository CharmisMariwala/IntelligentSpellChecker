document.getElementById("checkButton").addEventListener("click", function () {

    let text = document.getElementById("inputText").value;

    fetch("/check", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({
            text: text
        })
    })

    .then(response => response.json())

    .then(data => {

        // Show the entered text in Original Text
        document.getElementById("originalText").value = data.original;

        // Keep Corrected Text empty for now
        document.getElementById("correctedText").value = data.corrected;
        document.getElementById("suggestions").value = "Suggestions will appear here.";

    });

});

document.getElementById("acceptButton").addEventListener("click", function () {

    let selected =
        document.getElementById("suggestionList").value;

    document.getElementById("correctedText").value = selected;

});