import XCTest

final class GaitSmokeTests: XCTestCase {
    func testStartingSessionLoadsBundledModel() {
        let app = XCUIApplication()
        app.launch()
        let start = app.buttons["Начать сессию"]
        XCTAssertTrue(start.waitForExistence(timeout: 20))
        start.tap()

        // The iOS simulator reports no accelerometer after the model warm-up.
        XCTAssertTrue(app.staticTexts["Акселерометр недоступен"].waitForExistence(timeout: 20))
    }

    func testRecordingReportsMissingAccelerometerOnSimulator() {
        let app = XCUIApplication()
        app.launch()

        let record = app.buttons["Записать акселерометр"]
        XCTAssertTrue(record.waitForExistence(timeout: 20))
        record.tap()

        XCTAssertTrue(app.staticTexts["Акселерометр недоступен"].waitForExistence(timeout: 20))
    }
}
