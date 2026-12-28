package ai.flymind.phone

import android.app.Activity
import android.os.Bundle
import ai.flymind.device.BrainScreen

class MainActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        BrainScreen.show(this, "phone", compact = false)
    }
}
