const puppeteer = require('puppeteer-core');
const path = require('path');

(async () => {
    try {
        console.log('Launching browser...');
        const browser = await puppeteer.launch({
            executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
            headless: 'new'
        });
        
        console.log('Opening page...');
        const page = await browser.newPage();
        
        // Wait for dom to be ready and network to be idle
        const filePath = 'file:///' + path.resolve('index.html').replace(/\\/g, '/');
        await page.goto(filePath, { waitUntil: 'networkidle0' });
        
        console.log('Generating PDF...');
        await page.pdf({
            path: 'presentation.pdf',
            printBackground: true,
            width: '1920px',
            height: '1080px',
            landscape: true,
            margin: { top: 0, right: 0, bottom: 0, left: 0 },
            pageRanges: '1-21' // 21 slides
        });
        
        console.log('PDF Generated Successfully at presentation.pdf');
        await browser.close();
    } catch (e) {
        console.error('Error generating PDF:', e);
        process.exit(1);
    }
})();
