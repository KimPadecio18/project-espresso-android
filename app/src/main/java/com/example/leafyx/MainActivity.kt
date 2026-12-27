package com.example.leafyx

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.ImageView
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import org.tensorflow.lite.Interpreter
import java.nio.ByteBuffer
import java.nio.ByteOrder

class MainActivity : AppCompatActivity() {

    private lateinit var interpreter: Interpreter
    private lateinit var labels: List<String>

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        val imageView = findViewById<ImageView>(R.id.imageView)
        val resultText = findViewById<TextView>(R.id.resultText)
        val pickButton = findViewById<Button>(R.id.pickButton)

        // Load the model and the labels from the assets folder
        val modelBytes = assets.open("leafyx_model.tflite").readBytes()
        val modelBuffer = ByteBuffer.allocateDirect(modelBytes.size)
            .order(ByteOrder.nativeOrder())
        modelBuffer.put(modelBytes)
        modelBuffer.rewind()
        interpreter = Interpreter(modelBuffer)
        labels = assets.open("labels.txt").bufferedReader().readLines()

        val pickImage = registerForActivityResult(
            ActivityResultContracts.GetContent()
        ) { uri: Uri? ->
            if (uri != null) {
                imageView.setImageURI(uri)
                resultText.text = classify(uri)
            }
        }

        pickButton.setOnClickListener { pickImage.launch("image/*") }
    }

    private fun classify(uri: Uri): String {
        // 1. Read the photo and shrink it to 224 x 224
        val stream = contentResolver.openInputStream(uri) ?: return "Could not open photo"
        val original = BitmapFactory.decodeStream(stream)
        stream.close()
        val bitmap = Bitmap.createScaledBitmap(original, 224, 224, true)

        // 2. Turn the pixels into numbers (raw 0 to 255 values, like in training)
        val input = ByteBuffer.allocateDirect(4 * 224 * 224 * 3)
            .order(ByteOrder.nativeOrder())
        val pixels = IntArray(224 * 224)
        bitmap.getPixels(pixels, 0, 224, 0, 0, 224, 224)
        for (p in pixels) {
            input.putFloat(((p shr 16) and 0xFF).toFloat()) // red
            input.putFloat(((p shr 8) and 0xFF).toFloat())  // green
            input.putFloat((p and 0xFF).toFloat())          // blue
        }
        input.rewind()

        // 3. Run the model
        val output = Array(1) { FloatArray(labels.size) }
        interpreter.run(input, output)

        // 4. Find the best guess and show it
        val scores = output[0]
        var best = 0
        for (i in scores.indices) if (scores[i] > scores[best]) best = i
        val name = labels[best]
            .replace("Pepper,_bell___", "")
            .replace("_", " ")
        val percent = (scores[best] * 100).toInt()
        return if (percent < 65) {
            "Not sure: best guess is $name ($percent%). Try a clearer photo."
        } else {
            "$name ($percent%)"
        }
    }
}